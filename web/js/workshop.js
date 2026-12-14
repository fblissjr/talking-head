import {
  activateCharacterVersion,
  archiveCharacter,
  auditionCharacterVoice,
  createCharacter,
  createCharacterMemory,
  createCharacterPreset,
  deleteCharacterVersion,
  deleteMemory,
  deleteSavedSession,
  deleteSavedSessions,
  designCharacterVoice,
  downloadAllCharactersZip,
  downloadCharacterZip,
  draftCharacterIdea,
  dreamCharacterMemories,
  fetchCharacter,
  fetchCharacterMemories,
  fetchCharacters,
  fetchCharacterVersions,
  fetchHeylookPresets,
  fetchModelsCatalog,
  fetchSavedSessions,
  fetchVoiceCatalog,
  importCharactersZip,
  ingestMediaFile,
  linkCharacterPreset,
  mirrorCharacterPortrait,
  patchCharacter,
  previewDesignedVoice,
  registerCharacterVoice,
  syncCharacterPreset,
} from "./api.js";
import { confirmAction } from "./confirm_dialog.js";
import { openCropDialog } from "./crop_dialog.js";
import { createGuidedCreatorController } from "./guided_creator.js";
import { formatVoiceIngestReceipt } from "./voice_receipt.js";

export { formatVoiceIngestReceipt };

/*
 * Character Workshop.
 *
 * Voice model, as the user sees it: a character's voice comes from exactly one of three
 * sources. The server stores it as (voice_mode, voice_id, voice_ref_sha256):
 *
 *   builtin  voice_mode "custom_voice", voice_id = a speaker of the TTS model or "default"
 *   clone    voice_mode "cloned_voice", backed by a recording (extras.voice_source "recording")
 *   design   voice_mode "cloned_voice", backed by a generated sample (extras.voice_source "description")
 *
 * The selected source is part of the form like any other field: nothing about the voice
 * changes until Save. Save writes the text fields and portrait, then applies the selected
 * source: a built-in speaker, a clone of the recording chosen here, the generated sample in
 * the player, or a switch back to the recording or sample already on file.
 */

const FALLBACK_CATALOG = {
  reachable: false,
  default_voice: "default",
  builtin: { available: true, model: null, voices: [], verified: false, supports_style: true, max_style_chars: 512 },
  clone: {
    available: false,
    model: null,
    supports_style: false,
    max_style_chars: 512,
    reason: "Voice options could not be loaded.",
  },
  design: { available: false, model: null, max_description_chars: 512, reason: "Voice options could not be loaded." },
};

const DREAM_SKIP_REASONS = {
  no_new_turns: "Nothing new to learn: there are no conversations since the last time.",
  memory_disabled: "Memories are turned off for this character.",
  live_turn_active: "A call is in progress. Try again when it ends.",
};

const byId = (id) => document.getElementById(id);

/** Turn "HTTP 400: {"detail":"..."}" from the API helpers into the server's own sentence. */
function explain(err) {
  const raw = String((err && err.message) || err || "Unknown error");
  const m = raw.match(/^HTTP (\d+): ([\s\S]*)$/);
  if (!m) return raw;
  const body = m[2];
  let detail = "";
  try {
    const parsed = JSON.parse(body);
    if (parsed && typeof parsed.detail === "string") detail = parsed.detail;
  } catch {
    // The API helpers truncate long bodies, which can cut the JSON short.
    const partial = body.match(/"detail"\s*:\s*"((?:[^"\\]|\\.)*)/);
    if (partial) detail = partial[1].replace(/\\"/g, '"');
  }
  if (m[1] === "409" && /concurrently|conflict/i.test(detail || body)) {
    return "This character was changed somewhere else (another tab, or a restore). Reopen it and try again.";
  }
  if (detail) return detail;
  if (m[1] === "403") return "Your profile is not allowed to do this.";
  return body || `The server answered with status ${m[1]}.`;
}

function prettyVoiceName(name) {
  const clean = String(name || "").replace(/[_-]+/g, " ").trim();
  return clean ? clean.charAt(0).toUpperCase() + clean.slice(1) : "Default";
}

/** Which source the saved voice comes from. */
function savedSourceOf(v) {
  if (!v || v.voice_mode !== "cloned_voice") return "builtin";
  return referenceKindOf(v) === "design" ? "design" : "clone";
}

/** What the stored reference audio is: a recording ("clone"), a designed sample ("design"), or null. */
export function referenceKindOf(v) {
  if (!v) return null;
  const tagged = (v.extras && v.extras.voice_source) || v.voice_source;
  if (tagged === "description" || tagged === "voice_design") return "design";
  if (tagged === "recording" || tagged === "recorded_clone") return "clone";
  // Versions saved before the source was recorded: designed voices carry "_vd_" in their name,
  // and stashed designed voices switched to Built-in retain voice_design_description.
  if (v.voice_mode === "cloned_voice" && /_vd_/.test(v.voice_id || "")) return "design";
  const designDesc = String(
    v.voice_design_description ?? (v.extras && v.extras.voice_design_description) ?? ""
  ).trim();
  if (v.voice_ref_sha256 && designDesc) return "design";
  if (v.voice_ref_sha256) return "clone";
  return v.voice_mode === "cloned_voice" ? "clone" : null;
}

/**
 * Summarize delivery/style overrides that can pitch-shift, formant-shift, or steer over
 * a cloned voice recording. Pure helper so Workshop UI and unit tests share one source of truth.
 */
export function describeCloneDeliveryOverrides({
  speed = 1.0,
  pitch = 0.0,
  voiceFx = "none",
  ttsInstruct = "",
  ttsProsody = null,
  dumbMode = false,
  supportsStyle = true,
  supportsProsody = true,
} = {}) {
  const resettable = [];
  const numPitch = Number(pitch) || 0.0;
  const numSpeed = Number(speed);
  const effSpeed = Number.isFinite(numSpeed) && numSpeed > 0 ? numSpeed : 1.0;
  const fx = String(voiceFx || "none").trim().toLowerCase();

  if (Math.abs(numPitch) >= 0.05) {
    resettable.push(`pitch ${numPitch > 0 ? "+" : ""}${numPitch} st (shifts vocal formants)`);
  }
  if (Math.abs(effSpeed - 1.0) >= 0.01) {
    resettable.push(`speed ${effSpeed}x`);
  }
  if (fx && fx !== "none") {
    resettable.push(`${fx} effect`);
  }
  if (supportsStyle && String(ttsInstruct || "").trim()) {
    resettable.push("speaking style");
  }
  const activeProsody =
    supportsProsody && ttsProsody && typeof ttsProsody === "object"
      ? Object.values(ttsProsody).filter((v) => Number.isFinite(Number(v)) && Math.abs(Number(v)) >= 0.01).length
      : 0;
  if (activeProsody > 0) {
    resettable.push("prosody sliders");
  }

  const dumbModeActive = Boolean(dumbMode);
  const all = dumbModeActive ? [...resettable, "Dumb AI mode"] : [...resettable];
  let message = "";
  if (resettable.length > 0 && dumbModeActive) {
    message = `Active delivery settings (${resettable.join(", ")}) will alter or disguise your cloned voice. Reset delivery to neutral to hear the clean clone. Dumb AI mode is also on (live calls apply looser comedy cadence while preserving voice identity).`;
  } else if (resettable.length > 0) {
    message = `Active delivery settings (${resettable.join(", ")}) will alter or disguise your cloned voice. Reset delivery to neutral to hear the clean clone.`;
  } else if (dumbModeActive) {
    message =
      "Dumb AI mode is on: live calls apply looser comedy cadence and slightly slower pacing while preserving your voice identity.";
  }
  return { resettable, dumbModeActive, all, message };
}

/**
 * Resolve effective TTS style / prosody / dynamic-mood capabilities for the currently
 * selected Workshop voice source (`builtin`, `clone`, or `design`).
 */
export function resolveWorkshopVoiceCapabilities({
  selectedSource = "builtin",
  voiceCatalog = FALLBACK_CATALOG,
  modelsCatalog = { tts_models: [] },
} = {}) {
  const isCloneSource = selectedSource === "clone" || selectedSource === "design";
  const rows = Array.isArray(modelsCatalog && modelsCatalog.tts_models)
    ? modelsCatalog.tts_models
    : [];
  const targetModelId = isCloneSource
    ? voiceCatalog && voiceCatalog.clone && voiceCatalog.clone.model
    : voiceCatalog && voiceCatalog.builtin && voiceCatalog.builtin.model;
  const matchedModel = targetModelId ? rows.find((m) => m.id === targetModelId) || null : null;

  const supportsStyle = isCloneSource
    ? !!(voiceCatalog && voiceCatalog.clone && voiceCatalog.clone.supports_style)
    : !(voiceCatalog && voiceCatalog.builtin && voiceCatalog.builtin.supports_style === false);

  let prosodyModel = null;
  if (matchedModel) {
    const hasAxes =
      !!matchedModel.supports_prosody &&
      Array.isArray(matchedModel.prosody_axes) &&
      matchedModel.prosody_axes.length > 0;
    prosodyModel = hasAxes ? matchedModel : null;
  } else if (!isCloneSource || supportsStyle) {
    prosodyModel =
      rows.find(
        (m) => m.resident && m.supports_prosody && Array.isArray(m.prosody_axes) && m.prosody_axes.length > 0
      ) ||
      rows.find(
        (m) => m.supports_prosody && Array.isArray(m.prosody_axes) && m.prosody_axes.length > 0
      ) ||
      null;
  }

  const supportsProsody = Boolean(prosodyModel);
  const supportsMood = Boolean(supportsStyle || supportsProsody);
  return {
    isCloneSource,
    targetModelId: targetModelId || null,
    prosodyModel,
    supportsStyle,
    supportsProsody,
    supportsMood,
  };
}

/**
 * Guard "Rewrite from scratch" (`mode === "draft"`) on a cloned-voice character so
 * drafted DSP/style/prosody tags cannot formant-shift or disguise the clone.
 * (`mode === "edit"` receives `voice_source: "clone"` in `current_character` and
 * still honors explicit user requests to tweak delivery.)
 */
export function filterWorkshopDraftForVoiceSource(
  draft,
  { mode = "draft", selectedSource = "builtin", supportsMood = true } = {}
) {
  const src = draft && typeof draft === "object" ? { ...draft } : {};
  if (mode === "draft" && (selectedSource === "clone" || selectedSource === "design")) {
    src.speech_speed = 1.0;
    src.speech_pitch_semitones = 0.0;
    src.voice_fx_preset = "none";
    src.tts_prosody = {};
    delete src.tts_instruct;
    delete src.voice;
    if (!supportsMood) {
      delete src.dynamic_emotion_instruct;
    }
  }
  return src;
}

/**
 * Parse Workshop per-character TTS sampling override inputs into:
 * - `patch`: 4-key map (with `null` for blank inputs so PATCH clears only those keys
 *   without touching API-only keys such as `language` or `repetition_penalty`)
 * - `audition`: non-null subset forwarded to `POST /api/characters/{id}/audition`
 * - `summaryParts`: compact drawer-summary tokens
 */
export function readWorkshopTtsOverrides({
  subtalkerTemperature = "",
  temperature = "",
  topK = "",
  seed = "",
} = {}) {
  const parseFloatOpt = (raw, lo, hi) => {
    const s = String(raw ?? "").trim();
    if (!s) return null;
    const n = parseFloat(s);
    if (!Number.isFinite(n)) return null;
    return Math.round(Math.max(lo, Math.min(hi, n)) * 100) / 100;
  };
  const parseIntOpt = (raw, lo, hi) => {
    const s = String(raw ?? "").trim();
    if (!s) return null;
    const n = Number(s);
    if (!Number.isFinite(n)) return null;
    return Math.max(lo, Math.min(hi, Math.round(n)));
  };

  const subT = parseFloatOpt(subtalkerTemperature, 0.0, 2.0);
  const temp = parseFloatOpt(temperature, 0.05, 2.0);
  const k = parseIntOpt(topK, 0, 2048);
  const sd = parseIntOpt(seed, 0, 4294967294);

  const patch = {
    subtalker_temperature: subT,
    temperature: temp,
    top_k: k,
    seed: sd,
  };
  const audition = {};
  const summaryParts = [];
  if (subT != null) {
    audition.subtalker_temperature = subT;
    summaryParts.push(`subT ${subT}`);
  }
  if (temp != null) {
    audition.temperature = temp;
    summaryParts.push(`ttsT ${temp}`);
  }
  if (k != null) {
    audition.top_k = k;
    summaryParts.push(`k ${k}`);
  }
  if (sd != null) {
    audition.seed = sd;
    summaryParts.push(`seed ${sd}`);
  }
  return { patch, audition, summaryParts };
}

/**
 * True when the Studio TTS sampling inputs differ from the character's saved `engine_overrides.qwen3_tts`.
 */
export function hasWorkshopTtsOverridesDiff(savedQtts = {}, currentPatch = {}) {
  const saved = savedQtts && typeof savedQtts === "object" ? savedQtts : {};
  const patch = currentPatch && typeof currentPatch === "object" ? currentPatch : {};
  for (const key of ["subtalker_temperature", "temperature", "top_k", "seed"]) {
    const rawSaved = saved[key];
    const sVal = rawSaved == null || rawSaved === "" ? null : Number(rawSaved);
    const rawCur = patch[key];
    const cVal = rawCur == null || rawCur === "" ? null : Number(rawCur);
    if (sVal == null && cVal == null) continue;
    if (sVal == null || cVal == null) return true;
    if (Math.abs(sVal - cVal) > 1e-4) return true;
  }
  return false;
}

/**
 * Fallback diff against `selectedChar` so mobile autofill/dictation or missed input events never silently drop edits.
 */
export function hasWorkshopFormChanges(savedChar, form = {}) {
  if (!savedChar || !savedChar.active_version) return false;
  const v = savedChar.active_version;
  const normList = (arr) =>
    (Array.isArray(arr) ? arr : [])
      .map((x) => String(x || "").trim())
      .filter(Boolean);
  const eqList = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);

  if (String(form.name || "").trim() !== String(v.name || "").trim()) return true;
  if (String(form.tagline || "").trim() !== String(v.tagline || "").trim()) return true;
  if (String(form.greeting || "").trim() !== String(v.greeting || "").trim()) return true;
  if (String(form.badge || "").trim() !== String(v.badge || "").trim()) return true;
  if (String(form.system_prompt ?? "") !== String(v.system_prompt ?? "")) return true;
  if (Boolean(form.dumb_mode) !== Boolean(v.extras && v.extras.dumb_mode)) return true;
  const savedApp = String(v.appearance_summary || (v.extras && v.extras.appearance_summary) || "").trim();
  if (String(form.appearance_summary || "").trim() !== savedApp) return true;
  const savedShowOwn =
    v.show_own_portrait != null
      ? Boolean(v.show_own_portrait)
      : !(v.extras && v.extras.show_own_portrait === false);
  if (Boolean(form.show_own_portrait ?? true) !== savedShowOwn) return true;
  const savedDesc = String(
    (v.extras && v.extras.voice_design_description) ?? (savedSourceOf(v) === "design" ? v.tts_instruct || "" : "")
  ).trim();
  if (String(form.voice_design_description || "").trim() !== savedDesc) return true;
  if (String(form.tts_instruct || "").trim() !== String(v.tts_instruct || "").trim()) return true;
  if (Math.abs((Number(form.speech_speed) || 1.0) - (Number(v.speech_speed) || 1.0)) > 1e-4) return true;
  if (Math.abs((Number(form.speech_pitch_semitones) || 0.0) - (Number(v.speech_pitch_semitones) || 0.0)) > 1e-4) return true;
  if (String(form.voice_fx_preset || "none") !== String(v.voice_fx_preset || "none")) return true;
  if (!eqList(normList(form.tags), normList(savedChar.tags))) return true;
  if (!eqList(normList(form.starter_hooks), normList(v.starter_hooks))) return true;

  const savedTemp =
    v.engine_overrides && v.engine_overrides.llm && v.engine_overrides.llm.temperature != null
      ? Number(v.engine_overrides.llm.temperature)
      : null;
  const curTemp = form.llm_temperature != null ? Number(form.llm_temperature) : null;
  if ((savedTemp == null) !== (curTemp == null)) return true;
  if (savedTemp != null && curTemp != null && Math.abs(savedTemp - curTemp) > 1e-4) return true;

  if (typeof form.dynamic_emotion_instruct === "boolean") {
    const savedDyn = !!(v.extras && v.extras.dynamic_emotion_instruct);
    if (form.dynamic_emotion_instruct !== savedDyn) return true;
  }

  const savedProsody = (v.engine_overrides && v.engine_overrides.tts_prosody) || {};
  const curProsody = form.tts_prosody || {};
  const pKeys = new Set([...Object.keys(savedProsody), ...Object.keys(curProsody)]);
  for (const k of pKeys) {
    if (Math.abs((Number(savedProsody[k]) || 0) - (Number(curProsody[k]) || 0)) > 1e-3) return true;
  }

  const savedQtts = (v.engine_overrides && v.engine_overrides.qwen3_tts) || {};
  if (hasWorkshopTtsOverridesDiff(savedQtts, form.tts_overrides)) return true;
  return false;
}

export function createWorkshopController({
  els,
  sendJson,
  logEvent,
  getProfileId,
  onCastUpdated,
  onCharacterActivated,
  onCallCharacter,
  onConversationsChanged,
}) {
  // Elements added with the voice rework are looked up here; main.js keeps the original map.
  const ui = {
    newForm: byId("ws-new-form"),
    newName: byId("ws-new-name"),
    newIdea: byId("ws-new-idea"),
    newPortrait: byId("ws-new-portrait"),
    newCreateBtn: byId("ws-new-create-btn"),
    newCancelBtn: byId("ws-new-cancel-btn"),
    newStatus: byId("ws-new-status"),
    emptyState: byId("ws-empty-state"),
    editorCard: byId("ws-editor-card"),
    memoriesCard: byId("ws-memories-card"),
    conversationsCard: byId("ws-conversations-card"),
    conversationsSummary: byId("ws-conversations-summary"),
    conversationsList: byId("ws-conversations-list"),
    conversationsDeleteAllBtn: byId("ws-conversations-delete-all-btn"),
    conversationsStatus: byId("ws-conversations-status"),
    historyCard: byId("ws-history-card"),
    historySummary: byId("ws-history-summary"),
    memoryStatus: byId("ws-memory-status"),
    dirtyFlag: byId("ws-dirty-flag"),
    voiceSummary: byId("ws-voice-summary"),
    voiceDetail: byId("ws-voice-detail"),
    voicePending: byId("ws-voice-pending"),
    sourceRadios: {
      builtin: byId("ws-source-builtin"),
      clone: byId("ws-source-clone"),
      design: byId("ws-source-design"),
    },
    sourceFlags: {
      builtin: byId("ws-source-flag-builtin"),
      clone: byId("ws-source-flag-clone"),
      design: byId("ws-source-flag-design"),
    },
    panels: {
      builtin: byId("ws-voice-panel-builtin"),
      clone: byId("ws-voice-panel-clone"),
      design: byId("ws-voice-panel-design"),
    },
    speaker: byId("ws-voice-speaker"),
    styleField: byId("ws-style-field"),
    styleNote: byId("ws-style-note"),
    builtinNote: byId("ws-builtin-note"),
    cloneUnavailable: byId("ws-clone-unavailable"),
    cloneGuardrail: byId("ws-clone-guardrail"),
    cloneGuardrailText: byId("ws-clone-guardrail-text"),
    cloneResetDeliveryBtn: byId("ws-clone-reset-delivery-btn"),
    cloneOnFile: byId("ws-clone-onfile"),
    cloneOnFileText: byId("ws-clone-onfile-text"),
    cloneOnFileAudio: byId("ws-clone-onfile-audio"),
    cloneFileLabel: byId("ws-clone-file-label"),
    cloneFileInput: byId("ws-clone-file-input"),
    cloneFileText: byId("ws-clone-file-text"),
    designUnavailable: byId("ws-design-unavailable"),
    designOnFile: byId("ws-design-onfile"),
    designOnFileText: byId("ws-design-onfile-text"),
    designOnFileAudio: byId("ws-design-onfile-audio"),
    voiceDesc: byId("ws-voice-desc"),
    designHint: byId("ws-design-hint"),
    clipOffer: byId("ws-clip-offer"),
    clipUse: byId("ws-clip-use"),
    deliverySummary: byId("ws-delivery-summary"),
    presetBox: byId("ws-preset-box"),
    presetSelect: byId("ws-preset-select"),
    presetLinkBtn: byId("ws-preset-link-btn"),
    presetSyncBtn: byId("ws-preset-sync-btn"),
    presetUnlinkBtn: byId("ws-preset-unlink-btn"),
    presetCreateBtn: byId("ws-preset-create-btn"),
    presetResolveRow: byId("ws-preset-resolve-row"),
    presetPullBtn: byId("ws-preset-pull-btn"),
    presetPushBtn: byId("ws-preset-push-btn"),
    presetRelinkBtn: byId("ws-preset-relink-btn"),
    presetCreateRow: byId("ws-preset-create-row"),
    presetNewName: byId("ws-preset-new-name"),
    presetCreateConfirmBtn: byId("ws-preset-create-confirm-btn"),
    presetCreateCancelBtn: byId("ws-preset-create-cancel-btn"),
    presetStatus: byId("ws-preset-status"),
    guidedNewBtn: byId("ws-guided-new-btn"),
    emptyGuidedBtn: byId("ws-empty-guided-btn"),
    guidedRebuildBtn: byId("ws-guided-rebuild-btn"),
    tags: byId("ws-tags"),
    starterHooks: byId("ws-starter-hooks"),
    metaSummary: byId("ws-meta-summary"),
    dynamicMood: byId("ws-dynamic-mood"),
    dynamicMoodHint: byId("ws-dynamic-mood-hint"),
    llmTemperature: byId("ws-llm-temperature"),
    tuningSummary: byId("ws-tuning-summary"),
    ttsProsodyBlock: byId("ws-tts-prosody-block"),
    ttsProsodyHint: byId("ws-tts-prosody-hint"),
    ttsProsodyResetBtn: byId("ws-tts-prosody-reset-btn"),
    ttsProsodySliders: byId("ws-tts-prosody-sliders"),
    ttsSubtalkerTemp: byId("ws-tts-subtalker-temp"),
    ttsTemperature: byId("ws-tts-temperature"),
    ttsTopK: byId("ws-tts-top-k"),
    ttsSeed: byId("ws-tts-seed"),
    ttsOverridesResetBtn: byId("ws-tts-overrides-reset-btn"),
  };

  let catalog = [];
  let voiceCatalog = FALLBACK_CATALOG;
  let modelsCatalog = { models: [], tts_models: [] };
  let presetCatalog = { available: false, presets: [], reason: null };
  let lastPresetSync = null;
  let selectedChar = null;
  let selectedSource = "builtin";
  let fieldsDirty = false;
  let pendingPortraitB64 = null;
  let pendingPortraitSha = null;
  let pendingFullFrameSha = null;
  let pendingPortraitCrop = null;
  let pendingVoiceRefSha = null;
  let pendingVoiceUrl = null;
  let pendingVoiceTranscript = "";
  let pendingVoiceInfo = ""; // where the pending recording came from, for display
  let pendingVoiceFromLook = false; // found in a video uploaded for the portrait
  let lastLookFile = null; // the last file uploaded under Look, so a crop change can redo it
  let handCropFile = null; // the photo behind the pending portrait, so it can be cut at full size
  let designSample = null; // { id, description } for the sample currently in the player
  let auditionObjectUrl = null;
  let designObjectUrl = null;
  let pendingTtsProsody = {};
  let pendingProsodyOrder = [];
  let dynamicMoodTouched = false;
  let ttsOverridesTouched = false;
  let activateOnNextSave = false;
  let pendingGuidedRebuildSessionId = null;
  let selectSeq = 0;
  let saving = false;

  // ── Status ────────────────────────────────────────────────────────────

  function setStatus(msg, kind = "") {
    if (!els.wsStatus) return;
    els.wsStatus.textContent = msg;
    els.wsStatus.className = "ws-status" + (kind ? ` is-${kind}` : "");
  }

  function setLocalStatus(el, msg, kind = "") {
    if (!el) return;
    el.textContent = msg;
    el.className = "ws-status" + (kind ? ` is-${kind}` : "");
  }

  function activeVersion() {
    return (selectedChar && selectedChar.active_version) || {};
  }

  // ── Dirty tracking ────────────────────────────────────────────────────

  function builtinChoiceIsPending() {
    if (!selectedChar || selectedSource !== "builtin") return false;
    const v = activeVersion();
    if (savedSourceOf(v) !== "builtin") return true;
    const savedId = String(v.voice_id || "default").toLowerCase();
    return String((ui.speaker && ui.speaker.value) || "default").toLowerCase() !== savedId;
  }

  /**
   * What pressing Save would do to the voice, given the selected source.
   * kind: "none" | "builtin" | "clone" | "design" | "switch" (back to audio on file) |
   *       "missing" (the source is selected but there is nothing to make a voice from).
   */
  function plannedVoiceChange() {
    if (!selectedChar) return { kind: "none" };
    const v = activeVersion();
    if (selectedSource === "builtin") {
      return builtinChoiceIsPending()
        ? { kind: "builtin", note: `switches to the built-in speaker ${speakerLabel(ui.speaker.value)}` }
        : { kind: "none" };
    }
    const cloneOk = voiceCatalog.clone.available !== false;
    if (selectedSource === "clone") {
      if (pendingVoiceRefSha) {
        return cloneOk
          ? { kind: "clone", note: "clones the voice from the new recording" }
          : { kind: "missing", note: "Voice cloning is not available right now, so the voice stays as it is." };
      }
      if (savedSourceOf(v) === "clone") return { kind: "none" };
      if (referenceKindOf(v) === "clone" && v.voice_ref_sha256) {
        return { kind: "switch", label: "recorded", note: "switches back to the recorded voice" };
      }
      return { kind: "missing", note: "Choose a recording to clone. Until then the voice stays as it is." };
    }
    if (designSample) {
      return cloneOk
        ? { kind: "design", note: "keeps the sample in the player as the voice" }
        : { kind: "missing", note: "Voice cloning is not available right now, so a designed voice cannot be kept." };
    }
    if (savedSourceOf(v) === "design") return { kind: "none" };
    if (referenceKindOf(v) === "design" && v.voice_ref_sha256) {
      return { kind: "switch", label: "designed", note: "switches back to the designed voice" };
    }
    return { kind: "missing", note: "Generate a sample to design a voice. Until then the voice stays as it is." };
  }

  function voiceChangeIsPending() {
    return ["builtin", "clone", "design", "switch"].includes(plannedVoiceChange().kind);
  }

  function isDirty() {
    return fieldsDirty || voiceChangeIsPending();
  }

  function renderDirty() {
    if (ui.dirtyFlag) ui.dirtyFlag.classList.toggle("hidden", !isDirty());
  }

  function markDirty() {
    fieldsDirty = true;
    renderDirty();
  }

  function confirmDiscard(action) {
    if (!isDirty()) return true;
    const name = activeVersion().name || (selectedChar && selectedChar.display_name) || "this character";
    return window.confirm(`You have unsaved changes to ${name}. ${action} and lose them?`);
  }

  // ── Cast list ─────────────────────────────────────────────────────────

  function voiceShortLabel(v) {
    const src = savedSourceOf(v);
    if (src === "clone") return "cloned voice";
    if (src === "design") return "designed voice";
    return "built-in voice";
  }

  function renderGrid() {
    if (!els.wsGrid) return;
    els.wsGrid.innerHTML = "";
    if (catalog.length === 0) {
      const empty = document.createElement("p");
      empty.className = "ws-hint";
      empty.textContent = 'No characters yet. Press "Guided creator" or "Quick new" to make the first one.';
      els.wsGrid.appendChild(empty);
      return;
    }
    catalog.forEach((c) => {
      const v = c.active_version || {};
      const card = document.createElement("div");
      card.className = "char-card" + (selectedChar && selectedChar.id === c.id ? " active" : "");

      const thumb = document.createElement("div");
      thumb.className = "char-thumb";
      if (c.portrait_url) {
        const img = document.createElement("img");
        img.src = c.portrait_url;
        img.alt = v.name || c.display_name;
        thumb.appendChild(img);
      } else {
        thumb.textContent = (v.name || c.display_name || "?").slice(0, 2).toUpperCase();
      }

      const info = document.createElement("div");
      info.className = "char-card-info";
      const title = document.createElement("div");
      title.className = "char-card-name";
      title.textContent = v.name || c.display_name;
      const sub = document.createElement("div");
      sub.className = "char-card-tag";
      sub.textContent = v.tagline || c.slug;
      const meta = document.createElement("div");
      meta.className = "char-card-meta mono";
      meta.textContent = `${voiceShortLabel(v)}${c.is_builtin ? " · stock character" : ""}`;
      info.append(title, sub, meta);

      card.append(thumb, info);
      card.addEventListener("click", () => {
        if (selectedChar && selectedChar.id === c.id) return;
        if (!confirmDiscard("Switch character")) return;
        selectCharacter(c.id).catch((err) => setStatus(`Could not open that character: ${explain(err)}`, "error"));
      });
      els.wsGrid.appendChild(card);
    });
  }

  async function loadModelsCatalog() {
    try {
      const data = await fetchModelsCatalog();
      modelsCatalog = {
        models: Array.isArray(data && data.models) ? data.models : [],
        tts_models: Array.isArray(data && data.tts_models) ? data.tts_models : [],
      };
    } catch (_) {}
  }

  function parseTagsInput() {
    if (!ui.tags) return [];
    const seen = new Set();
    const out = [];
    String(ui.tags.value || "")
      .split(",")
      .forEach((raw) => {
        const tag = raw.trim();
        if (!tag || seen.has(tag.toLowerCase())) return;
        seen.add(tag.toLowerCase());
        out.push(tag);
      });
    return out;
  }

  function parseStarterHooksInput() {
    if (!ui.starterHooks) return [];
    const seen = new Set();
    const out = [];
    String(ui.starterHooks.value || "")
      .split(/\r?\n/)
      .forEach((raw) => {
        const hook = raw.trim();
        if (!hook || seen.has(hook.toLowerCase()) || out.length >= 3) return;
        seen.add(hook.toLowerCase());
        out.push(hook);
      });
    return out;
  }

  function readLlmTemperatureInput() {
    if (!ui.llmTemperature) return null;
    const raw = String(ui.llmTemperature.value || "").trim();
    if (!raw) return null;
    const n = parseFloat(raw);
    if (!Number.isFinite(n)) return null;
    return Math.round(Math.max(0.0, Math.min(2.0, n)) * 100) / 100;
  }

  function renderMetaSummary() {
    if (!ui.metaSummary) return;
    const tags = parseTagsInput();
    const hooks = parseStarterHooksInput();
    const parts = [];
    if (tags.length) parts.push(`${tags.length} tag${tags.length === 1 ? "" : "s"}`);
    if (hooks.length) parts.push(`${hooks.length} starter${hooks.length === 1 ? "" : "s"}`);
    ui.metaSummary.textContent = parts.length ? parts.join(" · ") : "none";
  }

  function formatAxisWeightsSummary(weights) {
    const active = Object.entries(weights || {}).filter(([, v]) => Math.abs(Number(v)) >= 0.01);
    return active.map(([k, v]) => `${k} ${Number(v) >= 0 ? "+" : ""}${Number(v).toFixed(1)}`).join(" · ");
  }

  function activeVoiceCapabilities() {
    return resolveWorkshopVoiceCapabilities({
      selectedSource,
      voiceCatalog,
      modelsCatalog,
    });
  }

  function readCurrentTtsOverrides() {
    return readWorkshopTtsOverrides({
      subtalkerTemperature: ui.ttsSubtalkerTemp ? ui.ttsSubtalkerTemp.value : "",
      temperature: ui.ttsTemperature ? ui.ttsTemperature.value : "",
      topK: ui.ttsTopK ? ui.ttsTopK.value : "",
      seed: ui.ttsSeed ? ui.ttsSeed.value : "",
    });
  }

  function renderTuningSummary() {
    if (!ui.tuningSummary) return;
    const caps = activeVoiceCapabilities();
    const parts = [];
    if (caps.supportsMood && ui.dynamicMood && ui.dynamicMood.checked) parts.push("mood on");
    const temp = readLlmTemperatureInput();
    if (temp != null) parts.push(`T ${temp}`);
    if (caps.supportsProsody) {
      const pCount = Object.values(pendingTtsProsody || {}).filter((v) => Math.abs(Number(v)) >= 0.01).length;
      if (pCount > 0) parts.push(`prosody (${pCount})`);
    }
    const ttsOv = readCurrentTtsOverrides();
    parts.push(...ttsOv.summaryParts);
    ui.tuningSummary.textContent = parts.length ? parts.join(" · ") : "defaults";
  }

  function updateWorkshopProsodyHint(maxAxes = null) {
    if (!ui.ttsProsodyHint) return;
    const effMax =
      maxAxes != null
        ? maxAxes
        : (Number(ui.ttsProsodySliders?.dataset.maxAxes || 0) || null);
    const txt = formatAxisWeightsSummary(pendingTtsProsody);
    const activeCount = Object.keys(pendingTtsProsody || {}).length;
    const capNote = effMax && activeCount >= effMax ? ` (max ${effMax})` : "";
    const styleActive = !!(
      els.wsTtsInstruct &&
      !els.wsTtsInstruct.disabled &&
      els.wsTtsInstruct.value.trim()
    );
    const supNote = activeCount > 0 && styleActive ? " · suppresses Speaking Style" : "";
    ui.ttsProsodyHint.textContent = txt ? `${txt}${capNote}${supNote}` : "neutral (0)";
  }

  function renderWorkshopProsodySliders() {
    const caps = activeVoiceCapabilities();
    if (ui.dynamicMood) {
      ui.dynamicMood.disabled = !caps.supportsMood;
      const toggleLabel = ui.dynamicMood.closest(".toggle");
      const disabledReason = "Unsupported on active voice model (e.g. Base ICL)";
      if (toggleLabel) {
        toggleLabel.classList.toggle("is-disabled", !caps.supportsMood);
        toggleLabel.title = caps.supportsMood
          ? "Lets compatible voices pick a per-reply vocal mood (laughing, excited, whispered, etc.)"
          : disabledReason;
      }
      if (ui.dynamicMoodHint) {
        ui.dynamicMoodHint.textContent = caps.supportsMood ? "" : disabledReason;
        ui.dynamicMoodHint.classList.toggle("hidden", caps.supportsMood);
      }
    }
    if (!ui.ttsProsodyBlock || !ui.ttsProsodySliders) return;
    const ttsInfo = caps.prosodyModel;
    const axes =
      ttsInfo && ttsInfo.supports_prosody && Array.isArray(ttsInfo.prosody_axes)
        ? ttsInfo.prosody_axes
        : [];
    if (axes.length === 0) {
      ui.ttsProsodyBlock.classList.add("hidden");
      return;
    }
    ui.ttsProsodyBlock.classList.remove("hidden");
    const minW = Number.isFinite(Number(ttsInfo.prosody_weight_min)) ? Number(ttsInfo.prosody_weight_min) : -2.0;
    const maxW = Number.isFinite(Number(ttsInfo.prosody_weight_max)) ? Number(ttsInfo.prosody_weight_max) : 2.0;
    const maxAxes = Number.isFinite(Number(ttsInfo.max_prosody_axes)) && Number(ttsInfo.max_prosody_axes) > 0
      ? Number(ttsInfo.max_prosody_axes)
      : null;
    if (ui.ttsProsodySliders) {
      ui.ttsProsodySliders.dataset.maxAxes = maxAxes != null ? String(maxAxes) : "";
    }
    const nextKey = `${axes.join(",")}|${minW}|${maxW}|${maxAxes ?? ""}`;
    if ((ui.ttsProsodySliders.dataset.axesKey || "") !== nextKey) {
      ui.ttsProsodySliders.dataset.axesKey = nextKey;
      ui.ttsProsodySliders.innerHTML = "";
      axes.forEach((axis) => {
        const row = document.createElement("label");
        row.className = "prosody-slider-row";
        const name = document.createElement("span");
        name.className = "prosody-axis-name";
        name.textContent = axis;
        const input = document.createElement("input");
        input.type = "range";
        input.min = String(minW);
        input.max = String(maxW);
        input.step = "0.1";
        input.dataset.axis = axis;
        const valSpan = document.createElement("span");
        valSpan.className = "prosody-axis-val mono";
        input.addEventListener("input", () => {
          const v = Math.round((parseFloat(input.value) || 0) * 100) / 100;
          if (Math.abs(v) >= 0.01) {
            pendingTtsProsody[axis] = v;
            pendingProsodyOrder = pendingProsodyOrder.filter((k) => k !== axis);
            pendingProsodyOrder.push(axis);
            if (maxAxes && Object.keys(pendingTtsProsody).length > maxAxes) {
              while (Object.keys(pendingTtsProsody).length > maxAxes && pendingProsodyOrder.length > 0) {
                const evict = pendingProsodyOrder.shift();
                if (!evict || evict === axis) continue;
                delete pendingTtsProsody[evict];
                const evictedInp = ui.ttsProsodySliders.querySelector(`input[data-axis="${CSS.escape(evict)}"]`);
                if (evictedInp) {
                  evictedInp.value = "0";
                  if (evictedInp.nextElementSibling) evictedInp.nextElementSibling.textContent = "+0.0";
                }
              }
            }
          } else {
            delete pendingTtsProsody[axis];
            pendingProsodyOrder = pendingProsodyOrder.filter((k) => k !== axis);
          }
          valSpan.textContent = `${v >= 0 ? "+" : ""}${v.toFixed(1)}`;
          updateWorkshopProsodyHint(maxAxes);
          renderTuningSummary();
          renderCloneGuardrail();
          markDirty();
        });
        input.addEventListener("change", () => input.dispatchEvent(new Event("input")));
        row.append(name, input, valSpan);
        ui.ttsProsodySliders.appendChild(row);
      });
    }
    ui.ttsProsodySliders.querySelectorAll("input[data-axis]").forEach((inp) => {
      if (document.activeElement === inp) return;
      const v = Number((pendingTtsProsody && pendingTtsProsody[inp.dataset.axis]) || 0);
      inp.value = String(v);
      const valSpan = inp.nextElementSibling;
      if (valSpan) valSpan.textContent = `${v >= 0 ? "+" : ""}${v.toFixed(1)}`;
    });
    updateWorkshopProsodyHint(maxAxes);
  }

  async function loadVoiceCatalog() {
    try {
      const data = await fetchVoiceCatalog();
      voiceCatalog = {
        ...FALLBACK_CATALOG,
        ...data,
        builtin: { ...FALLBACK_CATALOG.builtin, ...(data.builtin || {}) },
        clone: { ...FALLBACK_CATALOG.clone, ...(data.clone || {}) },
        design: { ...FALLBACK_CATALOG.design, ...(data.design || {}) },
      };
    } catch (err) {
      voiceCatalog = FALLBACK_CATALOG;
    }
  }

  async function loadPresetCatalog() {
    try {
      const data = await fetchHeylookPresets();
      presetCatalog = {
        available: !!data.available,
        presets: Array.isArray(data.presets) ? data.presets : [],
        reason: data.reason || null,
      };
    } catch (err) {
      presetCatalog = { available: false, presets: [], reason: explain(err) };
    }
  }

  function renderPresetBox(syncInfo = lastPresetSync) {
    if (!ui.presetBox) return;
    if (syncInfo !== lastPresetSync) lastPresetSync = syncInfo;
    const presets = presetCatalog.presets || [];
    const avail = !!presetCatalog.available;
    const linkedId = (selectedChar && selectedChar.heylook_preset_id) || "";
    const linkedName = (selectedChar && selectedChar.heylook_preset_name) || "";
    const isLinked = !!(linkedId || linkedName);
    const linkedMatch = presets.find((p) => linkedId && p.id === linkedId) || null;
    const syncStatus = (syncInfo && syncInfo.status) || "";
    const suggested = (syncInfo && syncInfo.suggested_preset) || null;
    const canSync = !(syncInfo && syncInfo.can_sync === false);

    if (ui.presetSelect) {
      const prev = ui.presetSelect.value;
      ui.presetSelect.innerHTML = "";
      const placeholder = document.createElement("option");
      placeholder.value = "";
      placeholder.textContent = avail
        ? presets.length
          ? "Choose a heylook preset..."
          : "No presets on heylook yet"
        : "heylook presets unavailable";
      ui.presetSelect.appendChild(placeholder);
      presets.forEach((p) => {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = p.name || p.id;
        ui.presetSelect.appendChild(opt);
      });
      if (isLinked && !linkedMatch) {
        const missingOpt = document.createElement("option");
        missingOpt.value = linkedId || `__name__:${linkedName}`;
        missingOpt.textContent = `${linkedName || linkedId.slice(0, 12)} (not found on heylook)`;
        ui.presetSelect.appendChild(missingOpt);
      }
      if (linkedMatch) {
        ui.presetSelect.value = linkedMatch.id;
      } else if (isLinked) {
        ui.presetSelect.value = linkedId || `__name__:${linkedName}`;
      } else if (prev && [...ui.presetSelect.options].some((o) => o.value === prev)) {
        ui.presetSelect.value = prev;
      } else {
        ui.presetSelect.value = "";
      }
      ui.presetSelect.disabled = !canSync || (!avail && !isLinked);
    }

    if (ui.presetLinkBtn) {
      const chosen = ui.presetSelect ? ui.presetSelect.value : "";
      ui.presetLinkBtn.disabled = !avail || !canSync || !selectedChar || !chosen || chosen.startsWith("__name__:");
    }
    if (ui.presetSyncBtn) {
      ui.presetSyncBtn.classList.toggle("hidden", !isLinked);
      ui.presetSyncBtn.disabled = !avail || !isLinked;
    }
    if (ui.presetUnlinkBtn) {
      ui.presetUnlinkBtn.classList.toggle("hidden", !isLinked);
      ui.presetUnlinkBtn.disabled = !canSync || !isLinked;
    }
    if (ui.presetCreateBtn) {
      ui.presetCreateBtn.disabled = !avail || !canSync || !selectedChar;
    }

    const showBothDirections =
      avail &&
      canSync &&
      isLinked &&
      (syncStatus === "remote_ahead" || syncStatus === "local_ahead" || syncStatus === "conflict");
    const showPull = showBothDirections;
    const showPush = showBothDirections;
    const showRelink = avail && canSync && syncStatus === "missing" && !!(suggested && suggested.id);
    if (ui.presetPullBtn) {
      ui.presetPullBtn.classList.toggle("hidden", !showPull);
      ui.presetPullBtn.disabled = !showPull;
    }
    if (ui.presetPushBtn) {
      ui.presetPushBtn.classList.toggle("hidden", !showPush);
      ui.presetPushBtn.disabled = !showPush;
    }
    if (ui.presetRelinkBtn) {
      ui.presetRelinkBtn.classList.toggle("hidden", !showRelink);
      ui.presetRelinkBtn.disabled = !showRelink;
      if (showRelink) {
        ui.presetRelinkBtn.textContent = `Relink to "${suggested.name || suggested.id}"`;
      }
    }
    if (ui.presetResolveRow) {
      ui.presetResolveRow.classList.toggle("hidden", !(showPull || showPush || showRelink));
    }

    if (ui.presetStatus) {
      let msg = "";
      let warn = false;
      if (syncInfo && syncInfo.warning) {
        msg = syncInfo.warning;
        warn = true;
      } else if (isLinked && syncStatus === "local_ahead") {
        msg = canSync
          ? "Local instructions differ from heylook. Press Save or Push local to update heylook."
          : "Local instructions differ from heylook (admin required to sync).";
      } else if (isLinked && syncStatus === "remote_ahead") {
        msg = canSync
          ? "The heylook preset has newer instructions. Press Pull from heylook to load them."
          : "The heylook preset has newer instructions (admin required to pull).";
      } else if (isLinked) {
        if (linkedMatch) {
          msg = `Linked to "${linkedMatch.name}". Saves push changed instructions; use Pull or Push to sync edits from heylook.`;
        } else if (avail) {
          msg = "Linked heylook preset was not found on heylook. Unlink it or save as a new preset.";
          warn = true;
        } else {
          msg = `Linked to "${linkedName || linkedId.slice(0, 12)}" (heylook unreachable; using cached instructions).`;
        }
      } else if (!avail && presetCatalog.reason) {
        msg = `heylook presets unavailable: ${presetCatalog.reason}`;
      }
      ui.presetStatus.textContent = msg;
      ui.presetStatus.classList.toggle("ws-warn", warn);
      ui.presetStatus.classList.toggle("hidden", !msg);
    }
  }

  function showEditor(hasCharacter) {
    if (ui.emptyState) ui.emptyState.classList.toggle("hidden", hasCharacter);
    [ui.editorCard, ui.memoriesCard, ui.conversationsCard, ui.historyCard].forEach((card) => {
      if (card) card.classList.toggle("hidden", !hasCharacter);
    });
  }

  async function refreshCatalog(selectId = null) {
    // The speaker list comes from the speech server and can be slow when that is down.
    // The cast list (which also feeds the Call view) must never wait for it.
    loadVoiceCatalog()
      .then(() => {
        if (!selectedChar) return;
        renderSpeakerOptions((ui.speaker && ui.speaker.value) || "default");
        renderVoice();
      })
      .catch(() => {});
    loadPresetCatalog()
      .then(() => {
        if (selectedChar) renderPresetBox();
      })
      .catch(() => {});
    loadModelsCatalog()
      .then(() => {
        if (!selectedChar) return;
        renderWorkshopProsodySliders();
        renderTuningSummary();
        renderCloneGuardrail();
      })
      .catch(() => {});
    const data = await fetchCharacters();
    catalog = Array.isArray(data.characters) ? data.characters : [];
    renderGrid();
    onCastUpdated?.(catalog);
    const hasSelected = selectedChar && catalog.some((c) => c.id === selectedChar.id);
    // Re-opening the Workshop must not wipe edits in progress on the character already open.
    if (!selectId && hasSelected && isDirty()) {
      renderVoice();
      return;
    }
    const targetId = selectId || (hasSelected ? selectedChar.id : null) || (catalog[0] && catalog[0].id);
    if (targetId) {
      await selectCharacter(targetId, { preserveIfDirty: !selectId });
    } else {
      selectedChar = null;
      fieldsDirty = false;
      showEditor(false);
    }
  }

  // ── Editor: load a character ──────────────────────────────────────────

  function renderHeader() {
    if (!selectedChar) return;
    const v = activeVersion();
    const memories = selectedChar.memory_count || 0;
    els.wsCharTitle.textContent = v.name || selectedChar.display_name;
    els.wsCharMeta.textContent =
      `Version ${v.version_num || 1} · ${memories} ${memories === 1 ? "memory" : "memories"}` +
      (selectedChar.is_builtin ? " · stock character" : "");
    els.wsCharMeta.title = `id ${selectedChar.id} · slug ${selectedChar.slug} · revision ${selectedChar.row_version}`;
    if (els.wsDeleteBtn) els.wsDeleteBtn.classList.toggle("hidden", !!selectedChar.is_builtin);
  }

  // What a hand-framed portrait is cut from, best first: the photo just uploaded, the stored
  // uncut picture, or the portrait itself.
  function framingSource() {
    const pose = (key) => (selectedChar?.poses || []).find((p) => p.pose_key === key);
    const uncut = (sha, suggestion) => ({ source: `/api/blobs/${sha}`, suggestion, fullFrameSha: sha });
    if (handCropFile) return { source: handCropFile, suggestion: pendingPortraitCrop };
    if (pendingFullFrameSha) return uncut(pendingFullFrameSha, pendingPortraitCrop);
    if (pendingPortraitB64) return { source: pendingPortraitB64 };
    if (pendingPortraitSha) return { source: `/api/blobs/${pendingPortraitSha}` };
    const full = pose("full_frame");
    if (full) return uncut(full.blob_sha256, pose("default")?.crop);
    return selectedChar?.portrait_url ? { source: selectedChar.portrait_url } : null;
  }

  function syncAdjustFraming() {
    document.getElementById("ws-adjust-framing-btn")?.classList.toggle("hidden", !framingSource());
  }

  async function adjustFraming() {
    const from = framingSource();
    if (!from) return;
    const charId = selectedChar?.id;
    try {
      const framed = await openCropDialog(from);
      if (!framed || selectedChar?.id !== charId) return;
      pendingPortraitB64 = framed.dataUrl;
      pendingPortraitSha = null;
      pendingPortraitCrop = framed.meta;
      if (from.fullFrameSha) pendingFullFrameSha = from.fullFrameSha;
      els.wsPortraitPreview.src = framed.dataUrl;
      els.wsPortraitPreview.classList.remove("hidden");
      if (els.wsPortraitEmpty) els.wsPortraitEmpty.classList.add("hidden");
      markDirty();
      setStatus("Framing set. Press Save to keep it.", "ok");
    } catch (err) {
      setStatus(explain(err), "error");
    }
  }

  function clearPendingMedia() {
    handCropFile = null;
    pendingPortraitB64 = null;
    pendingPortraitSha = null;
    pendingFullFrameSha = null;
    pendingPortraitCrop = null;
    if (els.wsIngestPanel) els.wsIngestPanel.classList.add("hidden");
    if (els.wsIngestCandidates) els.wsIngestCandidates.innerHTML = "";
  }

  function clearPendingRecording() {
    pendingVoiceRefSha = null;
    pendingVoiceUrl = null;
    pendingVoiceTranscript = "";
    pendingVoiceInfo = "";
    pendingVoiceFromLook = false;
  }

  function clearPendingVoice() {
    clearPendingRecording();
    designSample = null;
  }

  async function selectCharacter(charId, { preserveIfDirty = false } = {}) {
    const seq = ++selectSeq;
    const char = await fetchCharacter(charId, { checkPreset: true });
    if (seq !== selectSeq) return;
    if (preserveIfDirty && selectedChar && selectedChar.id === charId && isDirty()) return;
    lastPresetSync = char.preset_sync || null;
    selectedChar = char;
    fieldsDirty = false;
    dynamicMoodTouched = false;
    ttsOverridesTouched = false;
    activateOnNextSave = false;
    pendingGuidedRebuildSessionId = null;
    clearPendingMedia();
    clearPendingVoice();
    if (ui.presetCreateRow) ui.presetCreateRow.classList.add("hidden");
    lastLookFile = null;
    if (auditionObjectUrl) {
      URL.revokeObjectURL(auditionObjectUrl);
      auditionObjectUrl = null;
    }
    if (designObjectUrl) {
      URL.revokeObjectURL(designObjectUrl);
      designObjectUrl = null;
    }
    if (els.wsAuditionAudio) {
      els.wsAuditionAudio.pause();
      els.wsAuditionAudio.classList.add("hidden");
    }
    if (ui.designOnFileAudio) {
      ui.designOnFileAudio.pause();
      ui.designOnFileAudio.classList.add("hidden");
    }
    const v = char.active_version || {};
    pendingTtsProsody = { ...((v.engine_overrides && v.engine_overrides.tts_prosody) || {}) };
    pendingProsodyOrder = Object.keys(pendingTtsProsody);

    els.wsName.value = v.name || "";
    els.wsTagline.value = v.tagline || "";
    els.wsGreeting.value = v.greeting || "";
    els.wsBadge.value = v.badge || "CUSTOM · LIVE";
    els.wsSystemPrompt.value = v.system_prompt || "";
    if (els.wsDumbMode) els.wsDumbMode.checked = !!(v.extras && v.extras.dumb_mode);
    if (els.wsAppearanceSummary) {
      els.wsAppearanceSummary.value =
        v.appearance_summary || (v.extras && v.extras.appearance_summary) || "";
    }
    if (els.wsShowOwnPortrait) {
      const showOwn =
        v.show_own_portrait != null
          ? !!v.show_own_portrait
          : !(v.extras && v.extras.show_own_portrait === false);
      els.wsShowOwnPortrait.checked = showOwn;
    }
    els.wsTtsInstruct.value = v.tts_instruct || "";
    els.wsSpeed.value = v.speech_speed ?? 1.0;
    if (els.wsPitch) els.wsPitch.value = v.speech_pitch_semitones ?? 0.0;
    if (els.wsVoiceFx) els.wsVoiceFx.value = v.voice_fx_preset || "none";
    if (ui.tags) ui.tags.value = (Array.isArray(char.tags) ? char.tags : []).join(", ");
    if (ui.starterHooks) {
      ui.starterHooks.value = (Array.isArray(v.starter_hooks) ? v.starter_hooks : []).join("\n");
    }
    if (ui.dynamicMood) {
      ui.dynamicMood.checked = !!(v.extras && v.extras.dynamic_emotion_instruct);
    }
    if (ui.llmTemperature) {
      const savedTemp =
        v.engine_overrides && v.engine_overrides.llm && v.engine_overrides.llm.temperature;
      ui.llmTemperature.value = savedTemp != null ? String(savedTemp) : "";
    }
    const savedQtts = (v.engine_overrides && v.engine_overrides.qwen3_tts) || {};
    if (ui.ttsSubtalkerTemp) {
      ui.ttsSubtalkerTemp.value =
        savedQtts.subtalker_temperature != null ? String(savedQtts.subtalker_temperature) : "";
    }
    if (ui.ttsTemperature) {
      ui.ttsTemperature.value =
        savedQtts.temperature != null ? String(savedQtts.temperature) : "";
    }
    if (ui.ttsTopK) {
      ui.ttsTopK.value = savedQtts.top_k != null ? String(savedQtts.top_k) : "";
    }
    if (ui.ttsSeed) {
      ui.ttsSeed.value = savedQtts.seed != null ? String(savedQtts.seed) : "";
    }
    if (els.wsIdeaInput) els.wsIdeaInput.value = "";
    if (ui.voiceDesc) {
      const savedDesc = v.extras && v.extras.voice_design_description;
      ui.voiceDesc.value =
        savedDesc != null
          ? savedDesc
          : savedSourceOf(v) === "design"
            ? v.tts_instruct || ""
            : "";
    }

    if (char.portrait_url) {
      els.wsPortraitPreview.src = char.portrait_url;
      els.wsPortraitPreview.classList.remove("hidden");
    } else {
      els.wsPortraitPreview.removeAttribute("src");
      els.wsPortraitPreview.classList.add("hidden");
    }
    syncAdjustFraming();
    // Without a portrait the renderer draws its default face, which reads as the wrong
    // character in a call. Say so here, where it can be fixed.
    if (els.wsPortraitEmpty) els.wsPortraitEmpty.classList.toggle("hidden", !!char.portrait_url);

    showEditor(true);
    renderHeader();
    renderGrid();
    selectedSource = savedSourceOf(v);
    renderVoice({ resetSpeaker: true });
    renderPresetBox(char.preset_sync || null);
    renderMetaSummary();
    renderWorkshopProsodySliders();
    renderTuningSummary();
    renderDeliverySummary();
    renderDirty();
    await Promise.all([loadVersions(char.id), loadMemories(char.id), loadConversations(char.id)]);
    if (seq !== selectSeq) return;
    if (char.preset_sync && char.preset_sync.warning) {
      setStatus(char.preset_sync.warning, "warn");
    } else {
      setStatus("Ready");
    }
    setLocalStatus(ui.memoryStatus, "");
    setLocalStatus(ui.conversationsStatus, "");
  }

  // ── Voice section ─────────────────────────────────────────────────────

  function speakerLabel(id) {
    const def = voiceCatalog.default_voice;
    if (!id || id === "default") {
      return def && def !== "default" ? `Default (${prettyVoiceName(def)})` : "Default";
    }
    return prettyVoiceName(id);
  }

  function describeSavedVoice(v) {
    const src = savedSourceOf(v);
    if (src === "clone") {
      return { text: "Cloned from a recording", detail: v.voice_id ? `voice id: ${v.voice_id}` : "" };
    }
    if (src === "design") {
      return { text: "Designed from a description", detail: v.voice_id ? `voice id: ${v.voice_id}` : "" };
    }
    return { text: `Built-in speaker: ${speakerLabel(v.voice_id || "default")}`, detail: "" };
  }

  function renderSpeakerOptions(wantedId) {
    if (!ui.speaker) return;
    const voices = Array.isArray(voiceCatalog.builtin.voices) ? [...voiceCatalog.builtin.voices] : [];
    voices.sort((a, b) => a.localeCompare(b, undefined, { sensitivity: "base" }));
    ui.speaker.innerHTML = "";
    const addOption = (value, label) => {
      const opt = document.createElement("option");
      opt.value = value;
      opt.textContent = label;
      ui.speaker.appendChild(opt);
    };
    addOption("default", speakerLabel("default"));
    voices.forEach((name) => addOption(name, prettyVoiceName(name)));
    const wanted = String(wantedId || "default");
    const match = [...ui.speaker.options].find((o) => o.value.toLowerCase() === wanted.toLowerCase());
    if (match) {
      ui.speaker.value = match.value;
    } else {
      // The speaker list could not confirm the saved name; keep it selectable rather than drop it.
      addOption(wanted, `${prettyVoiceName(wanted)} (saved, not in the speaker list)`);
      ui.speaker.value = wanted;
    }
  }

  function setAudioSource(audioEl, url) {
    if (!audioEl) return;
    if (url) {
      if (audioEl.getAttribute("src") !== url) audioEl.src = url;
      audioEl.classList.remove("hidden");
    } else {
      audioEl.pause();
      audioEl.removeAttribute("src");
      audioEl.classList.add("hidden");
    }
  }

  /** One box per source: the new audio waiting for Save if there is any, else what is on file. */
  function renderSourceAudio({ kind, box, textEl, audioEl, pendingUrl, pendingText, inUseText, onFileText }) {
    if (!box) return;
    const v = activeVersion();
    const inUse = savedSourceOf(v) === kind;
    const onFile = !inUse && referenceKindOf(v) === kind && !!v.voice_ref_sha256;
    const show = !!pendingUrl || inUse || onFile;
    box.classList.toggle("hidden", !show);
    box.classList.toggle("is-pending", !!pendingUrl);
    if (!show) {
      setAudioSource(audioEl, null);
      return;
    }
    if (pendingUrl) {
      textEl.textContent = pendingText;
      setAudioSource(audioEl, pendingUrl);
      return;
    }
    textEl.textContent = inUse
      ? v.voice_ref_sha256
        ? inUseText
        : "In use. This voice is registered on the speech server; no audio for it is stored here."
      : onFileText;
    setAudioSource(audioEl, v.voice_ref_sha256 ? `/api/blobs/${v.voice_ref_sha256}` : null);
  }

  function renderVoice({ resetSpeaker = false } = {}) {
    if (!selectedChar) return;
    const v = activeVersion();
    const savedSource = savedSourceOf(v);

    // Summary: what a call uses right now, and what Save would change.
    const saved = describeSavedVoice(v);
    if (ui.voiceSummary) ui.voiceSummary.textContent = saved.text;
    if (ui.voiceDetail) ui.voiceDetail.textContent = saved.detail;

    // Source tabs and panels.
    Object.entries(ui.sourceRadios).forEach(([key, radio]) => {
      if (radio) radio.checked = key === selectedSource;
    });
    Object.entries(ui.panels).forEach(([key, panel]) => {
      if (panel) panel.classList.toggle("hidden", key !== selectedSource);
    });
    Object.entries(ui.sourceFlags).forEach(([key, flag]) => {
      if (!flag) return;
      const ready = key === "clone" && !!pendingVoiceRefSha && savedSource !== "clone";
      flag.textContent = key === savedSource ? "In use" : ready ? "Recording ready" : "";
      flag.classList.toggle("is-ready", key !== savedSource && ready);
      flag.classList.toggle("hidden", !(key === savedSource || ready));
    });

    // Built-in panel.
    if (resetSpeaker || !ui.speaker.options.length) {
      renderSpeakerOptions(savedSource === "builtin" ? v.voice_id || "default" : "default");
    }
    const builtin = voiceCatalog.builtin;
    const builtinNotes = [];
    if (!builtin.voices || builtin.voices.length === 0) {
      builtinNotes.push(
        voiceCatalog.reachable
          ? "The speech model did not list its speakers, so only the default voice is offered."
          : "The speech server could not be reached, so only the default voice is offered. Reopen the Workshop once it is running to see every speaker."
      );
    }
    if (ui.builtinNote) {
      ui.builtinNote.textContent = builtinNotes.join(" ");
      ui.builtinNote.classList.toggle("hidden", builtinNotes.length === 0);
    }

    // Shared speaking-style input: enabled for Built-in when builtin supports style, and for
    // Clone / Design when the active voice-cloning model supports style (e.g. CustomVoice v2.0.351+).
    const isCloneSource = selectedSource === "clone" || selectedSource === "design";
    const styleOk = isCloneSource
      ? !!voiceCatalog.clone.supports_style
      : builtin.supports_style !== false;
    const styleMaxChars = isCloneSource
      ? voiceCatalog.clone.max_style_chars || 512
      : builtin.max_style_chars || 512;
    els.wsTtsInstruct.disabled = !styleOk;
    els.wsTtsInstruct.maxLength = styleMaxChars;
    if (ui.styleField) ui.styleField.classList.toggle("is-disabled", !styleOk);
    if (ui.styleNote) {
      let styleMsg = "";
      let styleWarn = false;
      if (!styleOk) {
        styleMsg = isCloneSource
          ? "The active voice-cloning model ignores a speaking style."
          : "This speech model ignores a speaking style.";
        styleWarn = true;
      } else if (isCloneSource) {
        styleMsg = "Optional delivery style applied on top of the cloned voice (also unlocks dynamic mood steering).";
      }
      ui.styleNote.textContent = styleMsg;
      ui.styleNote.classList.toggle("ws-warn", styleWarn);
      ui.styleNote.classList.toggle("hidden", !styleMsg);
    }

    // Clone panel.
    const cloneOk = voiceCatalog.clone.available !== false;
    if (ui.cloneUnavailable) {
      ui.cloneUnavailable.textContent = cloneOk
        ? ""
        : `${voiceCatalog.clone.reason || "Voice cloning is not available."} Cloning needs it, so this option cannot be used right now.`;
      ui.cloneUnavailable.classList.toggle("hidden", cloneOk);
    }
    const savedVoiceReceipt = formatVoiceIngestReceipt(v.voice_ref_meta);
    const savedReceiptSuffix = savedVoiceReceipt ? ` (${savedVoiceReceipt})` : "";
    renderSourceAudio({
      kind: "clone",
      box: ui.cloneOnFile,
      textEl: ui.cloneOnFileText,
      audioEl: ui.cloneOnFileAudio,
      pendingUrl: pendingVoiceRefSha ? pendingVoiceUrl : null,
      pendingText: `New recording${pendingVoiceInfo ? ` (${pendingVoiceInfo})` : ""}. Listen, then press Save to clone the voice from it.`,
      inUseText: `In use. This is the recording the voice was cloned from${savedReceiptSuffix}:`,
      onFileText: `On file${savedReceiptSuffix}, but not the voice in use. Press Save to switch back to it, or choose a different recording.`,
    });
    const hasRecording = !!pendingVoiceRefSha || (referenceKindOf(v) === "clone" && !!v.voice_ref_sha256);
    if (ui.cloneFileText) ui.cloneFileText.textContent = hasRecording ? "Choose a different recording" : "Choose a recording";
    if (ui.cloneFileInput) ui.cloneFileInput.disabled = !cloneOk;
    if (ui.cloneFileLabel) ui.cloneFileLabel.classList.toggle("is-disabled", !cloneOk);
    if (ui.clipOffer) {
      const offer = !!pendingVoiceRefSha && pendingVoiceFromLook && cloneOk;
      ui.clipOffer.classList.toggle("hidden", !offer);
      if (ui.clipUse) ui.clipUse.checked = offer && selectedSource === "clone";
    }

    // Design panel.
    const designOk = voiceCatalog.design.available !== false;
    if (ui.designUnavailable) {
      ui.designUnavailable.textContent = designOk
        ? ""
        : `${voiceCatalog.design.reason || "Voice design is not available."} Designing needs it, so this option cannot be used right now.`;
      ui.designUnavailable.classList.toggle("hidden", designOk);
    }
    renderSourceAudio({
      kind: "design",
      box: ui.designOnFile,
      textEl: ui.designOnFileText,
      audioEl: ui.designOnFileAudio,
      pendingUrl: designSample ? designObjectUrl : null,
      pendingText: "New sample. Press Save to keep it as the voice, or generate again for a different take.",
      inUseText: "In use. This is the sample the voice was made from:",
      onFileText: "On file, but not the voice in use. Press Save to switch back to it, or generate a new sample.",
    });
    if (ui.voiceDesc) ui.voiceDesc.maxLength = voiceCatalog.design.max_description_chars || 512;
    if (els.wsVoicePreviewBtn) {
      els.wsVoicePreviewBtn.disabled = !designOk;
      els.wsVoicePreviewBtn.textContent = designSample ? "Generate another take" : "Generate a sample";
    }
    if (ui.designHint) ui.designHint.textContent = designSample ? "" : "The sample opens with the greeting, then a line of small talk.";

    renderPendingVoice();
    renderWorkshopProsodySliders();
    renderTuningSummary();
    renderCloneGuardrail();
  }

  function renderCloneGuardrail() {
    if (!ui.cloneGuardrail) return;
    if (!selectedChar || (selectedSource !== "clone" && selectedSource !== "design")) {
      ui.cloneGuardrail.classList.add("hidden");
      return;
    }
    const caps = activeVoiceCapabilities();
    const info = describeCloneDeliveryOverrides({
      speed: parseFloat(els.wsSpeed.value) || 1.0,
      pitch: els.wsPitch ? parseFloat(els.wsPitch.value) || 0.0 : 0.0,
      voiceFx: els.wsVoiceFx ? els.wsVoiceFx.value : "none",
      ttsInstruct: els.wsTtsInstruct ? els.wsTtsInstruct.value : "",
      ttsProsody: pendingTtsProsody,
      dumbMode: !!(els.wsDumbMode && els.wsDumbMode.checked),
      supportsStyle: caps.supportsStyle,
      supportsProsody: caps.supportsProsody,
    });
    ui.cloneGuardrail.classList.toggle("hidden", !info.message);
    if (ui.cloneGuardrailText) ui.cloneGuardrailText.textContent = info.message;
    if (ui.cloneResetDeliveryBtn) {
      ui.cloneResetDeliveryBtn.classList.toggle("hidden", info.resettable.length === 0);
    }
  }

  function renderPendingVoice() {
    if (!ui.voicePending) return;
    const plan = plannedVoiceChange();
    let msg = "";
    if (plan.kind === "missing") msg = plan.note;
    else if (plan.kind !== "none") msg = `Not saved yet: ${plan.note} when you press Save.`;
    ui.voicePending.textContent = msg;
    ui.voicePending.classList.toggle("hidden", !msg);
    renderDirty();
  }

  function renderDeliverySummary() {
    if (!ui.deliverySummary) return;
    const parts = [];
    const speed = parseFloat(els.wsSpeed.value) || 1.0;
    const pitch = els.wsPitch ? parseFloat(els.wsPitch.value) || 0.0 : 0.0;
    const fx = els.wsVoiceFx ? els.wsVoiceFx.value : "none";
    if (Math.abs(speed - 1.0) > 0.001) parts.push(`speed ${speed}x`);
    if (Math.abs(pitch) > 0.001) parts.push(`pitch ${pitch > 0 ? "+" : ""}${pitch}`);
    if (fx && fx !== "none") parts.push(`${fx} effect`);
    ui.deliverySummary.textContent = parts.length ? parts.join(" · ") : "no adjustments";
    renderCloneGuardrail();
  }

  /**
   * Send a photo, video or recording to the server and stage what comes back.
   * forVoice: the file was chosen under Voice, so only its speech matters.
   * recrop: the same Look file again with a different crop; its speech is already staged.
   */
  async function runIngest(file, { forVoice, recrop = false }) {
    const framing = els.wsFramingSelect ? els.wsFramingSelect.value : "head_shoulders";
    const isImage = (file.type || "").startsWith("image/");
    setStatus(`Reading ${file.name}...`, "busy");
    const res = await ingestMediaFile(file, { framing, transcribe: !recrop && !isImage });
    const portraits = Array.isArray(res.portraits) ? res.portraits : [];

    if (!forVoice) {
      if (els.wsIngestCandidates) els.wsIngestCandidates.innerHTML = "";
      const selectCandidate = (cand, btnEl) => {
        // A crop is only as good as the face it was centred on. With no face found in a
        // photo, the crop is a guess at the middle, so the photo is used whole instead.
        const whole = isImage && cand.face_detected === false && !!cand.full_frame_sha256;
        pendingPortraitB64 = null;
        pendingPortraitSha = whole ? cand.full_frame_sha256 : cand.portrait_sha256;
        pendingFullFrameSha = cand.full_frame_sha256;
        pendingPortraitCrop = whole ? null : cand.crop_meta || null;
        // The stored full frame of a photo is downscaled, so cut from the photo itself.
        handCropFile = isImage ? file : null;
        syncAdjustFraming();
        els.wsPortraitPreview.src = whole ? cand.full_frame_url : cand.portrait_url;
        els.wsPortraitPreview.classList.remove("hidden");
        if (els.wsPortraitEmpty) els.wsPortraitEmpty.classList.add("hidden");
        if (els.wsIngestCandidates) {
          els.wsIngestCandidates.querySelectorAll(".ingest-thumb").forEach((el) => el.classList.remove("active"));
        }
        if (btnEl) btnEl.classList.add("active");
        markDirty();
      };
      if (portraits.length > 0) selectCandidate(portraits[0], null);
      // A photo gives one portrait, so there is nothing to choose between.
      const showStrip = portraits.length > 1 && els.wsIngestPanel && els.wsIngestCandidates;
      if (els.wsIngestPanel) els.wsIngestPanel.classList.toggle("hidden", !showStrip);
      if (showStrip) {
        portraits.forEach((cand, idx) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "ingest-thumb" + (idx === 0 ? " active" : "");
          btn.title = cand.face_detected === false ? "No face was detected in this frame" : `Frame at ${cand.timestamp_s}s`;
          const img = document.createElement("img");
          img.src = cand.portrait_url;
          img.alt = `Portrait option ${idx + 1}`;
          btn.appendChild(img);
          btn.addEventListener("click", () => selectCandidate(cand, btn));
          els.wsIngestCandidates.appendChild(btn);
        });
      }
    }

    if (res.voice_clip && !recrop) {
      pendingVoiceRefSha = res.voice_clip.voice_ref_sha256;
      pendingVoiceUrl = res.voice_clip.voice_url || `/api/blobs/${res.voice_clip.voice_ref_sha256}`;
      pendingVoiceTranscript = res.voice_clip.transcript || "";
      pendingVoiceInfo = formatVoiceIngestReceipt(res.voice_clip, file.name);
      pendingVoiceFromLook = !forVoice;
      if (forVoice) selectedSource = "clone";
    } else if (forVoice) {
      clearPendingRecording();
    }
    renderVoice();

    if (forVoice) {
      if (res.voice_clip) {
        setStatus("Recording ready. Listen to it, then press Save to clone the voice from it.", "ok");
      } else {
        setStatus(`No clear speech was found in ${file.name}. Try a clip with one person talking and no music.`, "error");
      }
    } else if (portraits.length === 0) {
      setStatus(
        res.voice_clip && !recrop
          ? `No usable picture was found in ${file.name}, but it has clear speech you can clone under Voice.`
          : res.no_speech
            ? `No picture and no clear speech were found in ${file.name}.`
            : `Nothing usable was found in ${file.name}.`,
        res.voice_clip && !recrop ? "warn" : "error"
      );
    } else {
      const noFace = portraits[0].face_detected === false;
      const bits = [
        portraits.length > 1
          ? `${portraits.length} portraits found: pick one, then press Save`
          : noFace && isImage
            ? "New portrait ready. No face was found to crop around, so the whole picture is used. Press Save to keep it"
            : noFace
              ? "No face was found, so the middle of the frame was used. Press Save to keep it, or try another file or crop"
              : "New portrait ready. Press Save to keep it",
      ];
      if (res.voice_clip && !recrop) bits.push("The video also has clear speech: tick the box under the portraits to use it as the voice");
      else if (res.no_speech && !recrop) bits.push("It has no clear speech, so its voice cannot be cloned");
      setStatus(`${bits.join(". ")}.`, noFace && !isImage ? "warn" : "ok");
    }
    logEvent(`Imported ${file.name} (${portraits.length} frames${res.voice_clip ? " + voice clip" : ""})`);
  }

  async function playBlob(audioEl, blob, previousUrl) {
    if (previousUrl) URL.revokeObjectURL(previousUrl);
    const url = URL.createObjectURL(blob);
    audioEl.src = url;
    audioEl.classList.remove("hidden");
    await audioEl.play().catch(() => {});
    return url;
  }

  function triggerBlobDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // ── Memories and history ──────────────────────────────────────────────

  async function loadMemories(charId) {
    if (!els.wsMemoriesList) return;
    const pid = typeof getProfileId === "function" ? getProfileId() : "family";
    const data = await fetchCharacterMemories(charId, pid);
    const items = Array.isArray(data.memories) ? data.memories : [];
    if (selectedChar && selectedChar.id === charId) {
      selectedChar.memory_count = items.length;
      renderHeader();
    }
    els.wsMemoriesList.innerHTML = "";
    if (items.length === 0) {
      const empty = document.createElement("div");
      empty.className = "ws-hint";
      empty.textContent = "Nothing remembered yet for this caller profile. Have a call, or add a fact below.";
      els.wsMemoriesList.appendChild(empty);
      return;
    }
    items.forEach((m) => {
      const row = document.createElement("div");
      row.className = "memory-row";
      const txt = document.createElement("span");
      txt.textContent = m.fact_text;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-ghost btn-sm";
      btn.textContent = "Forget";
      btn.title = "Permanently erase this memory";
      btn.addEventListener("click", async () => {
        try {
          await deleteMemory(m.id);
          await loadMemories(charId);
          setLocalStatus(ui.memoryStatus, "Memory permanently deleted.", "ok");
        } catch (err) {
          setLocalStatus(ui.memoryStatus, `Could not delete that memory: ${explain(err)}`, "error");
        }
      });
      row.append(txt, btn);
      els.wsMemoriesList.appendChild(row);
    });
  }

  async function loadConversations(charId) {
    if (!ui.conversationsList) return;
    const pid = typeof getProfileId === "function" ? getProfileId() : "family";
    let items = [];
    try {
      const data = await fetchSavedSessions({ profileId: pid, characterId: charId, limit: 50 });
      items = Array.isArray(data.sessions) ? data.sessions : [];
    } catch (err) {
      setLocalStatus(ui.conversationsStatus, `Could not load saved conversations: ${explain(err)}`, "error");
      return;
    }
    if (ui.conversationsSummary) {
      ui.conversationsSummary.textContent = `${items.length} saved`;
    }
    if (ui.conversationsDeleteAllBtn) {
      ui.conversationsDeleteAllBtn.classList.toggle("hidden", items.length === 0);
    }
    ui.conversationsList.innerHTML = "";
    if (items.length === 0) {
      const empty = document.createElement("div");
      empty.className = "ws-hint";
      empty.textContent = "No saved conversations for this character.";
      ui.conversationsList.appendChild(empty);
      return;
    }
    items.forEach((s) => {
      const row = document.createElement("div");
      row.className = "conversation-row";
      const meta = document.createElement("div");
      meta.className = "conversation-meta";
      const head = document.createElement("span");
      head.className = "conversation-head";
      const ts = String(s.last_turn_at || s.started_at || "").slice(0, 16).replace("T", " ");
      const count = Number(s.turn_count || 0);
      head.textContent = `${ts || s.id} · ${count} ${count === 1 ? "turn" : "turns"}`;
      meta.appendChild(head);
      if (s.preview_text) {
        const preview = document.createElement("span");
        preview.className = "conversation-preview";
        preview.textContent = s.preview_text;
        meta.appendChild(preview);
      }
      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn btn-ghost btn-sm";
      delBtn.textContent = "Delete";
      delBtn.addEventListener("click", async () => {
        const ok = await confirmAction({
          title: "Delete this saved conversation?",
          message: "This permanently erases the conversation transcript and turn metrics from SQLite. Saved memories are kept.",
          confirmLabel: "Delete",
        });
        if (!ok) return;
        try {
          await deleteSavedSession(s.id);
          await loadConversations(charId);
          onConversationsChanged?.();
          setLocalStatus(ui.conversationsStatus, "Conversation permanently deleted.", "ok");
        } catch (err) {
          setLocalStatus(ui.conversationsStatus, `Could not delete conversation: ${explain(err)}`, "error");
        }
      });
      row.append(meta, delBtn);
      ui.conversationsList.appendChild(row);
    });
  }

  async function loadVersions(charId) {
    const data = await fetchCharacterVersions(charId);
    const versions = Array.isArray(data.versions) ? data.versions : [];
    if (ui.historySummary) {
      ui.historySummary.textContent = `${versions.length} version${versions.length === 1 ? "" : "s"}`;
    }
    els.wsVersionsList.innerHTML = "";
    versions.forEach((v) => {
      const row = document.createElement("div");
      row.className = "version-row" + (v.is_active ? " active" : "");
      const text = document.createElement("span");
      text.className = "ws-version-text";
      const head = document.createElement("span");
      head.textContent = `Version ${v.version_num} · ${String(v.created_at || "").slice(0, 16).replace("T", " ")}`;
      const note = document.createElement("span");
      note.className = "ws-version-note";
      note.textContent = `${v.change_note || "Edit"} · ${voiceShortLabel(v)}`;
      text.append(head, note);
      row.appendChild(text);
      if (!v.is_active) {
        const actions = document.createElement("div");
        actions.className = "ws-version-actions";
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn btn-ghost btn-sm";
        btn.textContent = "Restore";
        btn.addEventListener("click", async () => {
          if (!confirmDiscard(`Restore version ${v.version_num}`)) return;
          try {
            const updated = await activateCharacterVersion(selectedChar.id, v.id, selectedChar.row_version);
            fieldsDirty = false;
            await refreshCatalog(updated.id);
            if (updated.preset_sync) renderPresetBox(updated.preset_sync);
            const notices = [updated.voice_notice, updated.preset_notice].filter(Boolean);
            setStatus(
              notices.length ? notices.join(" ") : `Version ${v.version_num} is current again.`,
              notices.length ? "warn" : "ok"
            );
            logEvent(`Restored v${v.version_num} of ${updated.display_name}`);
          } catch (err) {
            setStatus(`Could not restore that version: ${explain(err)}`, "error");
          }
        });
        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "btn btn-ghost btn-sm";
        delBtn.textContent = "Delete";
        delBtn.addEventListener("click", async () => {
          const ok = await confirmAction({
            title: `Delete version ${v.version_num}?`,
            message: `Permanently delete version ${v.version_num} (${v.change_note || "Edit"}) from ${selectedChar.display_name}?`,
            confirmLabel: "Delete version",
          });
          if (!ok) return;
          try {
            await deleteCharacterVersion(selectedChar.id, v.id);
            await loadVersions(selectedChar.id);
            setStatus(`Deleted version ${v.version_num}.`, "ok");
            logEvent(`Deleted v${v.version_num} of ${selectedChar.display_name}`);
          } catch (err) {
            setStatus(`Could not delete that version: ${explain(err)}`, "error");
          }
        });
        actions.append(btn, delBtn);
        row.appendChild(actions);
      } else {
        const tag = document.createElement("span");
        tag.className = "pill";
        tag.textContent = "current";
        row.appendChild(tag);
      }
      els.wsVersionsList.appendChild(row);
    });
  }

  // ── Events ────────────────────────────────────────────────────────────

  function bindEvents() {
    // Plain form fields: bind both input + change so iOS autofill/dictation always dirties cleanly.
    [
      els.wsName,
      els.wsTagline,
      els.wsGreeting,
      els.wsBadge,
      els.wsSystemPrompt,
      els.wsAppearanceSummary,
    ].forEach((el) => {
      if (!el) return;
      el.addEventListener("input", markDirty);
      el.addEventListener("change", markDirty);
    });
    if (ui.voiceDesc) {
      const onVoiceDescChange = () => {
        markDirty();
        if (designSample && ui.voiceDesc.value.trim() !== designSample.description) {
          designSample = null;
          renderVoice();
        }
      };
      ui.voiceDesc.addEventListener("input", onVoiceDescChange);
      ui.voiceDesc.addEventListener("change", onVoiceDescChange);
    }
    if (els.wsTtsInstruct) {
      const onStyleChange = () => {
        markDirty();
        renderCloneGuardrail();
        updateWorkshopProsodyHint();
      };
      els.wsTtsInstruct.addEventListener("input", onStyleChange);
      els.wsTtsInstruct.addEventListener("change", onStyleChange);
    }
    if (ui.tags) {
      const onTagsChange = () => {
        markDirty();
        renderMetaSummary();
      };
      ui.tags.addEventListener("input", onTagsChange);
      ui.tags.addEventListener("change", onTagsChange);
    }
    if (ui.starterHooks) {
      const onHooksChange = () => {
        markDirty();
        renderMetaSummary();
      };
      ui.starterHooks.addEventListener("input", onHooksChange);
      ui.starterHooks.addEventListener("change", onHooksChange);
    }
    if (ui.llmTemperature) {
      const onTempChange = () => {
        markDirty();
        renderTuningSummary();
      };
      ui.llmTemperature.addEventListener("input", onTempChange);
      ui.llmTemperature.addEventListener("change", onTempChange);
    }
    if (ui.dynamicMood) {
      ui.dynamicMood.addEventListener("change", () => {
        dynamicMoodTouched = true;
        markDirty();
        renderTuningSummary();
      });
    }
    [ui.ttsSubtalkerTemp, ui.ttsTemperature, ui.ttsTopK, ui.ttsSeed].forEach((el) => {
      if (!el) return;
      const onTtsOvChange = () => {
        ttsOverridesTouched = true;
        markDirty();
        renderTuningSummary();
      };
      el.addEventListener("input", onTtsOvChange);
      el.addEventListener("change", onTtsOvChange);
    });
    if (ui.ttsOverridesResetBtn) {
      ui.ttsOverridesResetBtn.addEventListener("click", () => {
        if (ui.ttsSubtalkerTemp) ui.ttsSubtalkerTemp.value = "";
        if (ui.ttsTemperature) ui.ttsTemperature.value = "";
        if (ui.ttsTopK) ui.ttsTopK.value = "";
        if (ui.ttsSeed) ui.ttsSeed.value = "";
        ttsOverridesTouched = true;
        renderTuningSummary();
        markDirty();
      });
    }
    if (ui.ttsProsodyResetBtn) {
      ui.ttsProsodyResetBtn.addEventListener("click", () => {
        pendingTtsProsody = {};
        pendingProsodyOrder = [];
        renderWorkshopProsodySliders();
        renderTuningSummary();
        renderCloneGuardrail();
        markDirty();
      });
    }
    if (ui.cloneResetDeliveryBtn) {
      ui.cloneResetDeliveryBtn.addEventListener("click", () => {
        if (!selectedChar) return;
        if (els.wsSpeed) els.wsSpeed.value = "1.0";
        if (els.wsPitch) els.wsPitch.value = "0";
        if (els.wsVoiceFx) els.wsVoiceFx.value = "none";
        if (els.wsTtsInstruct) els.wsTtsInstruct.value = "";
        pendingTtsProsody = {};
        pendingProsodyOrder = [];
        renderWorkshopProsodySliders();
        renderTuningSummary();
        renderDeliverySummary();
        renderCloneGuardrail();
        markDirty();
        setStatus("Delivery overrides reset to neutral. Press Save to keep.", "ok");
      });
    }
    if (els.wsDumbMode) {
      els.wsDumbMode.addEventListener("change", () => {
        markDirty();
        renderCloneGuardrail();
      });
    }
    if (els.wsShowOwnPortrait) els.wsShowOwnPortrait.addEventListener("change", markDirty);
    if (els.wsMirrorBtn) {
      els.wsMirrorBtn.addEventListener("click", async () => {
        if (!selectedChar) return;
        const curVer = activeVersion();
        const sha = pendingPortraitSha || curVer.primary_portrait_sha256 || null;
        if (!pendingPortraitB64 && !sha) {
          setStatus("Upload or pick a portrait first so the model can inspect it.", "warn");
          return;
        }
        els.wsMirrorBtn.disabled = true;
        setStatus("Inspecting portrait with vision model (Mirror Pass)...", "busy");
        try {
          const body = {
            portrait_b64: pendingPortraitB64 || undefined,
            portrait_sha256: !pendingPortraitB64 && sha ? sha : undefined,
            character_name: els.wsName ? els.wsName.value.trim() : "",
            force: false,
            save: false,
          };
          const res = await mirrorCharacterPortrait(selectedChar.id, body);
          if (els.wsAppearanceSummary && res && res.appearance_summary) {
            els.wsAppearanceSummary.value = res.appearance_summary;
            markDirty();
          }
          setStatus(
            res && res.cached
              ? "Loaded cached portrait description. Press Save to keep it on this character."
              : "Described portrait. Review or tweak it, then press Save to keep.",
            "ok"
          );
          logEvent(
            `Mirror Pass ${res && res.cached ? "(cached)" : "(fresh)"} via ${(res && res.model) || "VLM"}`
          );
        } catch (err) {
          setStatus(`Could not describe portrait: ${explain(err)}`, "error");
        } finally {
          els.wsMirrorBtn.disabled = false;
        }
      });
    }
    [els.wsSpeed, els.wsPitch, els.wsVoiceFx].forEach((el) => {
      if (!el) return;
      const onDeliveryChange = () => {
        markDirty();
        renderDeliverySummary();
      };
      el.addEventListener("input", onDeliveryChange);
      el.addEventListener("change", onDeliveryChange);
    });
    if (ui.speaker) ui.speaker.addEventListener("change", renderPendingVoice);

    Object.entries(ui.sourceRadios).forEach(([key, radio]) => {
      if (!radio) return;
      radio.addEventListener("change", () => {
        if (!radio.checked) return;
        selectedSource = key;
        renderVoice();
      });
    });

    /** The picture exactly as uploaded, for when the server cannot crop it. */
    const useImageAsIs = (file) => {
      const reader = new FileReader();
      reader.onload = () => {
        pendingPortraitB64 = reader.result;
        pendingPortraitSha = null;
        pendingFullFrameSha = null;
        pendingPortraitCrop = null;
        handCropFile = file;
        syncAdjustFraming();
        els.wsPortraitPreview.src = pendingPortraitB64;
        els.wsPortraitPreview.classList.remove("hidden");
        if (els.wsPortraitEmpty) els.wsPortraitEmpty.classList.add("hidden");
        if (els.wsIngestPanel) els.wsIngestPanel.classList.add("hidden");
        markDirty();
        setStatus("New portrait ready, used as it is because it could not be cropped. Press Save to keep it.", "warn");
      };
      reader.onerror = () => setStatus("That image could not be read. Try another file.", "error");
      reader.readAsDataURL(file);
    };

    const importLookFile = async (file, { recrop = false } = {}) => {
      try {
        await runIngest(file, { forVoice: false, recrop });
      } catch (err) {
        if ((file.type || "").startsWith("image/")) useImageAsIs(file);
        else setStatus(`Could not import ${file.name}: ${explain(err)}`, "error");
      }
    };

    els.wsPortraitInput.addEventListener("change", async () => {
      const file = els.wsPortraitInput.files?.[0];
      els.wsPortraitInput.value = "";
      if (!file) return;
      lastLookFile = file;
      await importLookFile(file);
    });

    document.getElementById("ws-adjust-framing-btn")?.addEventListener("click", adjustFraming);

    if (els.wsFramingSelect) {
      els.wsFramingSelect.addEventListener("change", () => {
        if (lastLookFile) importLookFile(lastLookFile, { recrop: true });
      });
    }

    if (ui.clipUse) {
      ui.clipUse.addEventListener("change", () => {
        selectedSource = ui.clipUse.checked ? "clone" : savedSourceOf(activeVersion());
        renderVoice();
      });
    }

    if (ui.cloneFileInput) {
      ui.cloneFileInput.addEventListener("change", async () => {
        const file = ui.cloneFileInput.files?.[0];
        if (!file) return;
        try {
          await runIngest(file, { forVoice: true });
        } catch (err) {
          setStatus(`Could not read ${file.name}: ${explain(err)}`, "error");
        } finally {
          ui.cloneFileInput.value = "";
        }
      });
    }

    if (ui.presetSelect) {
      ui.presetSelect.addEventListener("change", () => {
        if (ui.presetLinkBtn) {
          const chosen = ui.presetSelect.value;
          const canSync = !(lastPresetSync && lastPresetSync.can_sync === false);
          ui.presetLinkBtn.disabled =
            !presetCatalog.available || !canSync || !selectedChar || !chosen || chosen.startsWith("__name__:");
        }
      });
    }

    async function runExplicitPresetSync(direction) {
      if (!selectedChar) return;
      const actionLabel =
        direction === "push"
          ? "Push saved instructions to heylook (unsaved edits will be discarded)"
          : "Pull instructions from the heylook preset";
      if (!confirmDiscard(actionLabel)) return;
      if (ui.presetSyncBtn) ui.presetSyncBtn.disabled = true;
      if (ui.presetPullBtn) ui.presetPullBtn.disabled = true;
      if (ui.presetPushBtn) ui.presetPushBtn.disabled = true;
      setStatus("Syncing instructions with heylook...", "busy");
      try {
        const res = await syncCharacterPreset(selectedChar.id, {
          direction,
          row_version: selectedChar.row_version,
        });
        const syncInfo = res.preset_sync || {};
        if (syncInfo.changed && syncInfo.action === "pulled") fieldsDirty = false;
        await Promise.all([loadPresetCatalog(), refreshCatalog(res.id)]);
        renderPresetBox(syncInfo);
        if (syncInfo.warning) {
          setStatus(syncInfo.warning, "warn");
        } else if (syncInfo.changed && syncInfo.action === "pushed") {
          setStatus(`Pushed instructions to heylook preset "${syncInfo.preset_name}".`, "ok");
        } else if (syncInfo.changed) {
          setStatus(`Updated instructions from heylook preset "${syncInfo.preset_name}".`, "ok");
        } else {
          setStatus("Instructions already match the heylook preset.", "ok");
        }
      } catch (err) {
        setStatus(`Preset sync failed: ${explain(err)}`, "error");
      } finally {
        renderPresetBox();
      }
    }

    async function checkLinkedPresetStatus() {
      if (!selectedChar) return;
      const targetId = selectedChar.id;
      if (ui.presetSyncBtn) ui.presetSyncBtn.disabled = true;
      setStatus("Checking heylook preset...", "busy");
      try {
        const [, checked] = await Promise.all([
          loadPresetCatalog(),
          fetchCharacter(targetId, { checkPreset: true }),
        ]);
        if (!selectedChar || selectedChar.id !== targetId) return;
        const syncInfo = checked.preset_sync || {};
        const canSync = !(syncInfo && syncInfo.can_sync === false);
        renderPresetBox(syncInfo);
        if (syncInfo.warning) {
          setStatus(syncInfo.warning, "warn");
        } else if (syncInfo.status === "remote_ahead") {
          setStatus(
            canSync
              ? "The heylook preset has newer instructions. Press Pull from heylook to load them."
              : "The heylook preset has newer instructions (admin required to pull).",
            "warn"
          );
        } else if (syncInfo.status === "local_ahead") {
          setStatus(
            canSync
              ? "Local instructions differ from heylook. Press Save or Push local to update heylook."
              : "Local instructions differ from heylook (admin required to sync).",
            "warn"
          );
        } else if (isDirty()) {
          setStatus("Saved instructions match heylook (you have unsaved edits in the editor).", "warn");
        } else {
          setStatus("Instructions match the heylook preset.", "ok");
        }
      } catch (err) {
        if (selectedChar && selectedChar.id === targetId) {
          setStatus(`Could not check preset: ${explain(err)}`, "error");
        }
      } finally {
        if (selectedChar && selectedChar.id === targetId) {
          renderPresetBox();
        }
      }
    }

    if (ui.presetLinkBtn) {
      ui.presetLinkBtn.addEventListener("click", async () => {
        if (!selectedChar || !ui.presetSelect || !ui.presetSelect.value) return;
        if (!confirmDiscard("Link a heylook preset")) return;
        ui.presetLinkBtn.disabled = true;
        setStatus("Linking heylook preset...", "busy");
        try {
          const updated = await linkCharacterPreset(selectedChar.id, {
            row_version: selectedChar.row_version,
            preset_id: ui.presetSelect.value,
            pull: true,
          });
          fieldsDirty = false;
          await Promise.all([loadPresetCatalog(), refreshCatalog(updated.id)]);
          setStatus(`Linked heylook preset "${updated.preset_name || ui.presetSelect.value}".`, "ok");
          logEvent(`Linked ${updated.display_name} to heylook preset ${updated.heylook_preset_id}`);
        } catch (err) {
          setStatus(`Could not link preset: ${explain(err)}`, "error");
        } finally {
          renderPresetBox();
        }
      });
    }

    if (ui.presetSyncBtn) {
      ui.presetSyncBtn.addEventListener("click", checkLinkedPresetStatus);
    }
    if (ui.presetPullBtn) {
      ui.presetPullBtn.addEventListener("click", () => runExplicitPresetSync("pull"));
    }
    if (ui.presetPushBtn) {
      ui.presetPushBtn.addEventListener("click", () => runExplicitPresetSync("push"));
    }
    if (ui.presetRelinkBtn) {
      ui.presetRelinkBtn.addEventListener("click", async () => {
        const target = lastPresetSync && lastPresetSync.suggested_preset;
        if (!selectedChar || !target || !target.id) return;
        if (!confirmDiscard(`Relink to heylook preset "${target.name || target.id}"`)) return;
        ui.presetRelinkBtn.disabled = true;
        setStatus("Relinking heylook preset...", "busy");
        try {
          const updated = await linkCharacterPreset(selectedChar.id, {
            row_version: selectedChar.row_version,
            preset_id: target.id,
            pull: false,
          });
          fieldsDirty = false;
          await Promise.all([loadPresetCatalog(), refreshCatalog(updated.id)]);
          setStatus(
            `Relinked to heylook preset "${updated.preset_name || target.name}" (kept your local instructions; use Pull or Push if they differ).`,
            "ok"
          );
          logEvent(`Relinked ${updated.display_name} to heylook preset ${updated.heylook_preset_id}`);
        } catch (err) {
          setStatus(`Could not relink preset: ${explain(err)}`, "error");
        } finally {
          renderPresetBox();
        }
      });
    }

    if (ui.presetUnlinkBtn) {
      ui.presetUnlinkBtn.addEventListener("click", async () => {
        if (!selectedChar) return;
        if (!confirmDiscard("Unlink the heylook preset")) return;
        ui.presetUnlinkBtn.disabled = true;
        setStatus("Unlinking heylook preset...", "busy");
        try {
          const updated = await linkCharacterPreset(selectedChar.id, {
            row_version: selectedChar.row_version,
            preset_id: null,
          });
          lastPresetSync = null;
          await refreshCatalog(updated.id);
          setStatus("Unlinked from heylook preset. Instructions remain saved locally.", "ok");
        } catch (err) {
          setStatus(`Could not unlink preset: ${explain(err)}`, "error");
        } finally {
          renderPresetBox();
        }
      });
    }

    if (ui.presetCreateBtn && ui.presetCreateRow) {
      ui.presetCreateBtn.addEventListener("click", () => {
        if (!selectedChar) return;
        const opening = ui.presetCreateRow.classList.contains("hidden");
        ui.presetCreateRow.classList.toggle("hidden", !opening);
        if (opening && ui.presetNewName) {
          const charName = els.wsName.value.trim() || selectedChar.display_name || "Character";
          ui.presetNewName.value = `Talking Head: ${charName}`;
          ui.presetNewName.focus();
          ui.presetNewName.select();
        }
      });
    }

    if (ui.presetCreateCancelBtn && ui.presetCreateRow) {
      ui.presetCreateCancelBtn.addEventListener("click", () => {
        ui.presetCreateRow.classList.add("hidden");
      });
    }

    if (ui.presetCreateConfirmBtn) {
      ui.presetCreateConfirmBtn.addEventListener("click", async () => {
        if (!selectedChar) return;
        const presetName = (ui.presetNewName && ui.presetNewName.value.trim()) || "";
        if (!presetName) {
          setStatus("Enter a name for the new heylook preset.", "warn");
          ui.presetNewName?.focus();
          return;
        }
        if (
          isDirty() &&
          !window.confirm(
            "Create a new heylook preset using the instructions currently in the box? Any other unsaved changes (name, portrait, voice) will be discarded."
          )
        ) {
          return;
        }
        ui.presetCreateConfirmBtn.disabled = true;
        setStatus("Creating heylook preset...", "busy");
        try {
          const updated = await createCharacterPreset(selectedChar.id, {
            row_version: selectedChar.row_version,
            name: presetName,
            system_prompt: els.wsSystemPrompt.value,
          });
          if (ui.presetCreateRow) ui.presetCreateRow.classList.add("hidden");
          fieldsDirty = false;
          await Promise.all([loadPresetCatalog(), refreshCatalog(updated.id)]);
          setStatus(`Saved and linked heylook preset "${presetName}".`, "ok");
          logEvent(`Created heylook preset ${presetName} for ${updated.display_name}`);
        } catch (err) {
          setStatus(`Could not create preset: ${explain(err)}`, "error");
        } finally {
          ui.presetCreateConfirmBtn.disabled = false;
          renderPresetBox();
        }
      });
    }

    function collectCurrentCharacterSnapshot() {
      const v = activeVersion();
      return {
        name: els.wsName.value.trim(),
        tagline: els.wsTagline.value.trim(),
        badge: els.wsBadge.value.trim(),
        greeting: els.wsGreeting.value.trim(),
        system_prompt: els.wsSystemPrompt.value,
        appearance_summary: els.wsAppearanceSummary ? els.wsAppearanceSummary.value.trim() : "",
        show_own_portrait: els.wsShowOwnPortrait ? !!els.wsShowOwnPortrait.checked : true,
        tags: parseTagsInput(),
        starter_hooks: parseStarterHooksInput(),
        voice_source: selectedSource,
        voice_id:
          selectedSource === "builtin"
            ? (ui.speaker && ui.speaker.value) || v.voice_id || "default"
            : v.voice_id || "default",
        tts_instruct: els.wsTtsInstruct.value.trim(),
        voice_design_description: (ui.voiceDesc && ui.voiceDesc.value.trim()) || "",
        speech_speed: parseFloat(els.wsSpeed.value) || 1.0,
        speech_pitch_semitones: els.wsPitch ? parseFloat(els.wsPitch.value) || 0.0 : 0.0,
        voice_fx_preset: els.wsVoiceFx ? els.wsVoiceFx.value : "none",
        dumb_mode: !!(els.wsDumbMode && els.wsDumbMode.checked),
        tts_prosody: { ...pendingTtsProsody },
        llm_temperature: readLlmTemperatureInput(),
        dynamic_emotion_instruct: !!(ui.dynamicMood && ui.dynamicMood.checked),
      };
    }

    async function runAiWorkshop(mode) {
      if (!els.wsIdeaInput) return;
      const idea = els.wsIdeaInput.value.trim();
      if (!idea) {
        setStatus(
          mode === "edit"
            ? "Describe what you'd like to change first, then press Edit with AI."
            : "Type a character description first, then press Rewrite from scratch.",
          "warn"
        );
        els.wsIdeaInput.focus();
        return;
      }
      if (els.wsEditAiBtn) els.wsEditAiBtn.disabled = true;
      if (els.wsDraftBtn) els.wsDraftBtn.disabled = true;
      setStatus(mode === "edit" ? "Editing character attributes with AI..." : "Writing a draft...", "busy");
      try {
        const curVer = activeVersion();
        const portraitSha = pendingPortraitSha || curVer.primary_portrait_sha256 || undefined;
        const effectiveTranscript =
          pendingVoiceTranscript ||
          (selectedSource === "clone" ? String(curVer.voice_ref_text || "").trim() : "");
        const res = await draftCharacterIdea({
          idea,
          transcript: effectiveTranscript,
          current_name: els.wsName.value.trim(),
          mode,
          current_character: mode === "edit" ? collectCurrentCharacterSnapshot() : undefined,
          portrait_b64: pendingPortraitB64 || undefined,
          portrait_sha256: !pendingPortraitB64 ? portraitSha : undefined,
        });
        const d = filterWorkshopDraftForVoiceSource(res.draft || {}, {
          mode,
          selectedSource,
          supportsMood: activeVoiceCapabilities().supportsMood,
        });
        const applied = [];
        let touchedDesignDesc = false;

        if (d.name) {
          els.wsName.value = d.name;
          applied.push("name");
        }
        if (d.tagline) {
          els.wsTagline.value = d.tagline;
          applied.push("tagline");
        }
        if (d.badge) {
          els.wsBadge.value = d.badge;
          applied.push("badge");
        }
        if (d.greeting) {
          els.wsGreeting.value = d.greeting;
          applied.push("greeting");
        }
        if (d.system_prompt) {
          els.wsSystemPrompt.value = d.system_prompt;
          applied.push("personality");
        }
        if (typeof d.appearance_summary === "string" && els.wsAppearanceSummary) {
          els.wsAppearanceSummary.value = d.appearance_summary;
          if (d.appearance_summary) applied.push("appearance");
        }
        if (typeof d.show_own_portrait === "boolean" && els.wsShowOwnPortrait) {
          els.wsShowOwnPortrait.checked = d.show_own_portrait;
          applied.push(`own portrait ${d.show_own_portrait ? "on" : "off"}`);
        }
        if (Array.isArray(d.tags) && ui.tags) {
          ui.tags.value = d.tags.join(", ");
          if (d.tags.length) applied.push("tags");
        }
        if (Array.isArray(d.starter_hooks) && ui.starterHooks) {
          ui.starterHooks.value = d.starter_hooks.join("\n");
          if (d.starter_hooks.length) applied.push("starters");
        }
        if (typeof d.dumb_mode === "boolean" && els.wsDumbMode) {
          els.wsDumbMode.checked = d.dumb_mode;
          applied.push(`dumb AI ${d.dumb_mode ? "on" : "off"}`);
        }
        if (typeof d.dynamic_emotion_instruct === "boolean" && ui.dynamicMood) {
          ui.dynamicMood.checked = d.dynamic_emotion_instruct;
          dynamicMoodTouched = true;
          applied.push(`mood acting ${d.dynamic_emotion_instruct ? "on" : "off"}`);
        }
        if (typeof d.llm_temperature === "number" && Number.isFinite(d.llm_temperature) && ui.llmTemperature) {
          ui.llmTemperature.value = String(d.llm_temperature);
          applied.push(`temp ${d.llm_temperature}`);
        }
        if (d.tts_prosody && typeof d.tts_prosody === "object") {
          pendingTtsProsody = { ...d.tts_prosody };
          pendingProsodyOrder = Object.keys(pendingTtsProsody);
          if (Object.keys(pendingTtsProsody).length) applied.push("prosody");
        }
        const isLockedVoiceDraft =
          mode === "draft" && (selectedSource === "clone" || selectedSource === "design");
        if (isLockedVoiceDraft) {
          els.wsTtsInstruct.value = "";
        } else if (d.tts_instruct) {
          els.wsTtsInstruct.value = d.tts_instruct;
          // Never overwrite the VoiceDesign description while an unsaved generated take
          // is in the player, otherwise Save would lock an unrelated voice sample.
          if (ui.voiceDesc && !designSample && !d.voice_design_description) {
            ui.voiceDesc.value = d.tts_instruct;
            if (selectedSource === "design") touchedDesignDesc = true;
          }
          applied.push("speaking style");
        }
        if (d.voice_design_description && ui.voiceDesc && !designSample) {
          ui.voiceDesc.value = d.voice_design_description;
          if (selectedSource === "design") touchedDesignDesc = true;
          applied.push("voice description");
        }
        if (d.voice) {
          if (mode === "edit") {
            selectedSource = "builtin";
            renderSpeakerOptions(d.voice);
            applied.push(`speaker (${speakerLabel(d.voice)})`);
          } else if (selectedSource === "builtin") {
            renderSpeakerOptions(d.voice);
            applied.push(`speaker (${speakerLabel(d.voice)})`);
          }
        }
        const suppressNeutralDeliveryLog = isLockedVoiceDraft;
        if (typeof d.speech_speed === "number" && Number.isFinite(d.speech_speed)) {
          els.wsSpeed.value = d.speech_speed;
          if (!suppressNeutralDeliveryLog || Math.abs(d.speech_speed - 1.0) >= 0.01) {
            applied.push(`speed ${d.speech_speed}x`);
          }
        }
        if (
          typeof d.speech_pitch_semitones === "number" &&
          Number.isFinite(d.speech_pitch_semitones) &&
          els.wsPitch
        ) {
          els.wsPitch.value = d.speech_pitch_semitones;
          if (!suppressNeutralDeliveryLog || Math.abs(d.speech_pitch_semitones) >= 0.05) {
            applied.push(`pitch ${d.speech_pitch_semitones}`);
          }
        }
        if (d.voice_fx_preset && els.wsVoiceFx) {
          els.wsVoiceFx.value = d.voice_fx_preset;
          if (!suppressNeutralDeliveryLog || d.voice_fx_preset !== "none") {
            applied.push(`fx (${d.voice_fx_preset})`);
          }
        }

        renderVoice();
        renderMetaSummary();
        renderWorkshopProsodySliders();
        renderTuningSummary();
        renderDeliverySummary();
        if (applied.length > 0) {
          markDirty();
          const detail = res.summary || `Updated ${applied.join(", ")}`;
          const designNote = touchedDesignDesc
            ? " Click 'Generate a sample' under Design a voice to preview it, then press Save."
            : " Review the fields below, then press Save to keep.";
          setStatus(`${detail}.${designNote}`, "ok");
          logEvent(
            `${mode === "edit" ? "AI-edited" : "Drafted"} ${selectedChar ? selectedChar.display_name : "character"}: ${detail}`
          );
        } else {
          setStatus("AI did not suggest any changes for that instruction.", "warn");
        }
      } catch (err) {
        setStatus(`The AI edit failed and nothing was changed: ${explain(err)}`, "error");
      } finally {
        if (els.wsEditAiBtn) els.wsEditAiBtn.disabled = false;
        if (els.wsDraftBtn) els.wsDraftBtn.disabled = false;
      }
    }

    if (els.wsEditAiBtn) {
      els.wsEditAiBtn.addEventListener("click", () => runAiWorkshop("edit"));
    }
    if (els.wsDraftBtn) {
      els.wsDraftBtn.addEventListener("click", () => runAiWorkshop("draft"));
    }
    if (els.wsIdeaInput) {
      els.wsIdeaInput.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter") {
          ev.preventDefault();
          runAiWorkshop("edit");
        }
      });
    }

    if (els.wsAuditionBtn && els.wsAuditionAudio) {
      els.wsAuditionBtn.addEventListener("click", async () => {
        if (!selectedChar) return;
        const ttsOv = readCurrentTtsOverrides();
        const payload = {
          text: els.wsGreeting.value.trim(),
          speech_speed: parseFloat(els.wsSpeed.value) || 1.0,
          speech_pitch_semitones: els.wsPitch ? parseFloat(els.wsPitch.value) || 0.0 : 0.0,
          voice_fx_preset: els.wsVoiceFx ? els.wsVoiceFx.value : "none",
          tts_prosody: { ...(pendingTtsProsody || {}) },
          ...(ttsOverridesTouched ? ttsOv.patch : ttsOv.audition),
        };
        // Test what the form shows for a built-in voice (so speakers can be tried before
        // saving); otherwise the saved voice, resolved by the server exactly as a call does.
        let what = describeSavedVoice(activeVersion()).text;
        if (selectedSource !== "builtin" && voiceChangeIsPending()) {
          setStatus("Press Save first: the test speaks in the saved voice, and this one is not saved yet.", "warn");
          return;
        }
        if (selectedSource === "builtin") {
          payload.voice_mode = "custom_voice";
          payload.voice_id = ui.speaker.value || "default";
          payload.tts_instruct = els.wsTtsInstruct.value.trim();
          what = `Built-in speaker: ${speakerLabel(ui.speaker.value)}${builtinChoiceIsPending() ? " (not saved yet)" : ""}`;
        } else if (voiceCatalog.clone.supports_style) {
          payload.tts_instruct = els.wsTtsInstruct.value.trim();
        }
        els.wsAuditionBtn.disabled = true;
        setStatus(`Generating a test line. ${what}...`, "busy");
        try {
          const blob = await auditionCharacterVoice(selectedChar.id, payload);
          auditionObjectUrl = await playBlob(els.wsAuditionAudio, blob, auditionObjectUrl);
          setStatus(`Playing the test line. ${what}.`, "ok");
        } catch (err) {
          setStatus(`The test failed: ${explain(err)}`, "error");
        } finally {
          els.wsAuditionBtn.disabled = false;
        }
      });
    }

    if (els.wsVoicePreviewBtn && ui.designOnFileAudio) {
      els.wsVoicePreviewBtn.addEventListener("click", async () => {
        if (!selectedChar) return;
        const description = (ui.voiceDesc?.value || "").trim();
        if (!description) {
          setStatus("Describe the voice first, for example its age, accent and mood.", "warn");
          ui.voiceDesc?.focus();
          return;
        }
        els.wsVoicePreviewBtn.disabled = true;
        setStatus("Generating a sample of the described voice...", "busy");
        try {
          const { blob, sampleId } = await previewDesignedVoice(selectedChar.id, {
            instruct: description,
            sample_text: (els.wsGreeting?.value || "").trim(),
            expand_short_sample: true,
          });
          designSample = { id: sampleId, description };
          designObjectUrl = await playBlob(ui.designOnFileAudio, blob, designObjectUrl);
          setStatus("Sample ready. Press Save to keep it as the voice, or generate another take.", "ok");
        } catch (err) {
          setStatus(`Could not generate a sample: ${explain(err)}`, "error");
        } finally {
          renderVoice();
        }
      });
    }

    // New character: inline form instead of a browser prompt.
    const closeNewForm = () => {
      if (!ui.newForm) return;
      ui.newForm.classList.add("hidden");
      ui.newName.value = "";
      ui.newIdea.value = "";
      if (ui.newPortrait) ui.newPortrait.value = "";
      setLocalStatus(ui.newStatus, "");
    };
    els.wsNewBtn.addEventListener("click", () => {
      if (!ui.newForm) return;
      const opening = ui.newForm.classList.contains("hidden");
      if (!opening) {
        closeNewForm();
        return;
      }
      ui.newForm.classList.remove("hidden");
      ui.newName.focus();
    });
    if (ui.newCancelBtn) ui.newCancelBtn.addEventListener("click", closeNewForm);
    if (ui.newForm) {
      ui.newForm.addEventListener("submit", async (ev) => {
        ev.preventDefault();
        const name = ui.newName.value.trim();
        const idea = ui.newIdea.value.trim();
        if (!name) {
          setLocalStatus(ui.newStatus, "Give the character a name first.", "warn");
          ui.newName.focus();
          return;
        }
        if (!confirmDiscard("Create a new character")) return;
        ui.newCreateBtn.disabled = true;
        let draft = null;
        let draftError = "";
        let newPortraitB64 = null;
        try {
          const pFile = ui.newPortrait && ui.newPortrait.files && ui.newPortrait.files[0];
          if (pFile) {
            newPortraitB64 = await new Promise((resolve, reject) => {
              const reader = new FileReader();
              reader.onload = () => resolve(typeof reader.result === "string" ? reader.result : null);
              reader.onerror = () => reject(new Error("Could not read selected portrait"));
              reader.readAsDataURL(pFile);
            });
          }
          if (idea) {
            setLocalStatus(ui.newStatus, "Writing a first draft...", "busy");
            try {
              const res = await draftCharacterIdea({
                idea,
                transcript: "",
                current_name: name,
                portrait_b64: newPortraitB64 || undefined,
              });
              draft = res.draft || null;
            } catch (err) {
              draftError = explain(err);
            }
          }
          setLocalStatus(ui.newStatus, "Creating...", "busy");
          const created = await createCharacter({
            name,
            tagline: (draft && draft.tagline) || "",
            badge: (draft && draft.badge) || `${name.toUpperCase().slice(0, 14)} · LIVE`,
            greeting: (draft && draft.greeting) || "",
            appearance_summary: (draft && draft.appearance_summary) || "",
            show_own_portrait: draft && draft.show_own_portrait != null ? !!draft.show_own_portrait : true,
            voice_id: (draft && draft.voice) || "default",
            tts_instruct: (draft && draft.tts_instruct) || "",
            voice_design_description: (draft && draft.voice_design_description) || "",
            speech_speed:
              draft && typeof draft.speech_speed === "number" ? draft.speech_speed : 1.0,
            speech_pitch_semitones:
              draft && typeof draft.speech_pitch_semitones === "number"
                ? draft.speech_pitch_semitones
                : 0.0,
            voice_fx_preset: (draft && draft.voice_fx_preset) || "none",
            dumb_mode: !!(draft && draft.dumb_mode),
            dynamic_emotion_instruct:
              draft && typeof draft.dynamic_emotion_instruct === "boolean"
                ? draft.dynamic_emotion_instruct
                : undefined,
            tts_prosody:
              draft && draft.tts_prosody && typeof draft.tts_prosody === "object"
                ? draft.tts_prosody
                : undefined,
            llm_temperature:
              draft && typeof draft.llm_temperature === "number" && Number.isFinite(draft.llm_temperature)
                ? draft.llm_temperature
                : undefined,
            tags: draft && Array.isArray(draft.tags) ? draft.tags : undefined,
            starter_hooks: draft && Array.isArray(draft.starter_hooks) ? draft.starter_hooks : undefined,
            portrait_b64: newPortraitB64 || undefined,
            system_prompt: (draft && draft.system_prompt) || `You are ${name}.${idea ? ` ${idea}` : ""}`,
            raw_idea_text: idea,
            change_note: "Created in Workshop",
          });
          logEvent(`Created character ${created.display_name}`);
          closeNewForm();
          fieldsDirty = false;
          await refreshCatalog(created.id);
          sendJson({ type: "set_config", character_id: created.id });
          onCharacterActivated?.(created);
          if (draftError) {
            setStatus(
              `${name} was created, but the AI draft failed (${draftError}). Write the personality yourself, or try "Rewrite from scratch".`,
              "warn"
            );
          } else if (draft) {
            setStatus(`${name} was created from your description. Review the draft, then add a portrait and pick a voice.`, "ok");
          } else {
            setStatus(`${name} was created. Describe the personality, add a portrait and pick a voice, then press Save.`, "ok");
          }
        } catch (err) {
          setLocalStatus(ui.newStatus, `Could not create the character: ${explain(err)}`, "error");
        } finally {
          ui.newCreateBtn.disabled = false;
        }
      });
    }

    els.wsSaveBtn.addEventListener("click", async () => {
      if (!selectedChar || saving) return;
      if (!els.wsName.value.trim()) {
        setStatus("A character needs a name before it can be saved.", "warn");
        els.wsName.focus();
        return;
      }
      saving = true;
      els.wsSaveBtn.disabled = true;
      setStatus("Saving...", "busy");
      try {
        const ttsOv = readCurrentTtsOverrides();
        const savedVer = activeVersion();
        const savedQtts = (savedVer.engine_overrides && savedVer.engine_overrides.qwen3_tts) || {};
        const includeTtsOverrides = ttsOverridesTouched || hasWorkshopTtsOverridesDiff(savedQtts, ttsOv.patch);
        const payload = {
          row_version: selectedChar.row_version,
          name: els.wsName.value.trim(),
          tagline: els.wsTagline.value.trim(),
          greeting: els.wsGreeting.value.trim(),
          badge: els.wsBadge.value.trim(),
          system_prompt: els.wsSystemPrompt.value,
          dumb_mode: els.wsDumbMode ? !!els.wsDumbMode.checked : false,
          appearance_summary: els.wsAppearanceSummary ? els.wsAppearanceSummary.value.trim() : undefined,
          show_own_portrait: els.wsShowOwnPortrait ? !!els.wsShowOwnPortrait.checked : true,
          voice_design_description: ui.voiceDesc ? ui.voiceDesc.value.trim() : undefined,
          tts_instruct: els.wsTtsInstruct ? els.wsTtsInstruct.value.trim() : "",
          tags: parseTagsInput(),
          starter_hooks: parseStarterHooksInput(),
          tts_prosody: { ...pendingTtsProsody },
          llm_temperature: readLlmTemperatureInput(),
          speech_speed: parseFloat(els.wsSpeed.value) || 1.0,
          speech_pitch_semitones: els.wsPitch ? parseFloat(els.wsPitch.value) || 0.0 : 0.0,
          voice_fx_preset: els.wsVoiceFx ? els.wsVoiceFx.value : "none",
          change_note: "Workshop save",
        };
        const savedDynMood = savedVer.extras && savedVer.extras.dynamic_emotion_instruct;
        if (ui.dynamicMood && (dynamicMoodTouched || typeof savedDynMood === "boolean")) {
          payload.dynamic_emotion_instruct = !!ui.dynamicMood.checked;
        }
        if (includeTtsOverrides) {
          payload.tts_overrides = ttsOv.patch;
        }
        const plan = plannedVoiceChange();
        if (selectedSource === "builtin") {
          payload.voice_mode = "custom_voice";
          payload.voice_id = (ui.speaker && ui.speaker.value) || "default";
        } else if (plan.kind === "switch") {
          payload.voice_mode = "cloned_voice";
          payload.change_note = `Workshop save, switched to the ${plan.label} voice`;
        }
        if (pendingPortraitB64) payload.portrait_b64 = pendingPortraitB64;
        if (pendingPortraitSha) payload.primary_portrait_sha256 = pendingPortraitSha;
        if (pendingFullFrameSha) payload.full_frame_sha256 = pendingFullFrameSha;
        if (pendingPortraitCrop) payload.portrait_crop = pendingPortraitCrop;
        if (pendingGuidedRebuildSessionId) payload.guided_session_id = pendingGuidedRebuildSessionId;

        const formChanged =
          fieldsDirty ||
          hasWorkshopFormChanges(selectedChar, {
            ...payload,
            tts_overrides: ttsOv.patch,
          });
        const prevDesignDesc = String(
          (savedVer.extras && savedVer.extras.voice_design_description) ??
            (savedSourceOf(savedVer) === "design" ? savedVer.tts_instruct || "" : "")
        ).trim();
        const designDescChanged =
          selectedSource === "design" &&
          String(payload.voice_design_description || "").trim() !== prevDesignDesc;

        // Cloning and keeping a designed sample register audio with the speech server, so
        // each is its own request after the form is saved. When only the voice changed, the
        // form is not saved again, which would add an empty version.
        const needsVoiceStep = plan.kind === "clone" || plan.kind === "design";
        const hasPortrait = !!(pendingPortraitB64 || pendingPortraitSha);
        let updated = selectedChar;
        let savedFields = false;
        const shouldActivateAfterSave = activateOnNextSave;
        if (!needsVoiceStep || formChanged || hasPortrait) {
          updated = await patchCharacter(selectedChar.id, payload);
          savedFields = true;
          fieldsDirty = false;
          dynamicMoodTouched = false;
          ttsOverridesTouched = false;
          activateOnNextSave = false;
          pendingGuidedRebuildSessionId = null;
          clearPendingMedia();
          lastLookFile = null;
          if (!updated.no_changes) {
            logEvent(`Saved ${updated.display_name} v${updated.active_version?.version_num}`);
          }
        }

        if (savedFields && updated.no_changes && !needsVoiceStep) {
          selectedChar = updated;
          renderDirty();
          setStatus("No changes to save.", "ok");
          return;
        }

        let voiceError = "";
        let keptExactSample = true;
        const presetNotice = updated.preset_notice || "";
        const presetSyncOverride = presetNotice
          ? {
              status: updated.preset_conflict
                ? "conflict"
                : updated.preset_missing
                  ? "missing"
                  : "offline",
              preset_id: updated.heylook_preset_id || null,
              preset_name: updated.heylook_preset_name || null,
              suggested_preset: updated.suggested_preset || null,
              warning: presetNotice,
            }
          : null;
        if (needsVoiceStep) {
          setStatus(plan.kind === "clone" ? "Cloning the voice from your recording..." : "Keeping the designed voice...", "busy");
          try {
            if (plan.kind === "clone") {
              updated = await registerCharacterVoice(selectedChar.id, {
                row_version: updated.row_version,
                voice_name: `${selectedChar.slug}_${pendingVoiceRefSha.slice(0, 6)}`,
                voice_ref_sha256: pendingVoiceRefSha,
                ref_text: pendingVoiceTranscript,
                register_on_heylook: true,
              });
              clearPendingRecording();
            } else {
              updated = await designCharacterVoice(selectedChar.id, {
                instruct: designSample.description,
                sample_text: (els.wsGreeting?.value || "").trim(),
                lock_to_base: true,
                row_version: updated.row_version,
                sample_id: designSample.id,
                expand_short_sample: true,
              });
              keptExactSample = updated.kept_previewed_sample !== false;
              designSample = null;
            }
            logEvent(`Voice set to ${updated.active_version?.voice_id} for ${updated.display_name}`);
          } catch (err) {
            voiceError = explain(err);
          }
        }

        // Audio that was staged but not used by this save stays offered after the reload.
        const keep = {
          sha: pendingVoiceRefSha,
          url: pendingVoiceUrl,
          transcript: pendingVoiceTranscript,
          info: pendingVoiceInfo,
          fromLook: pendingVoiceFromLook,
          sample: designSample,
        };
        const viewedSource = selectedSource;
        await refreshCatalog(updated.id);
        if (shouldActivateAfterSave && !voiceError) {
          sendJson({ type: "set_config", character_id: updated.id });
          onCharacterActivated?.(updated);
        }
        if (presetSyncOverride) renderPresetBox(presetSyncOverride);
        if (keep.sha) {
          pendingVoiceRefSha = keep.sha;
          pendingVoiceUrl = keep.url;
          pendingVoiceTranscript = keep.transcript;
          pendingVoiceInfo = keep.info;
          pendingVoiceFromLook = keep.fromLook;
        }
        if (keep.sample) designSample = keep.sample;
        // Stay on the source the user was working in when it still needs something from them.
        if (voiceError || plan.kind === "missing") selectedSource = viewedSource;
        renderVoice();

        const version = `version ${updated.active_version?.version_num}`;
        if (voiceError) {
          setStatus(
            `${savedFields ? `Your edits were saved as ${version}, but the` : "The"} voice was not changed: ${voiceError}`,
            "error"
          );
        } else if (updated.voice_notice || presetNotice) {
          setStatus([updated.voice_notice, presetNotice].filter(Boolean).join(" "), "warn");
        } else if (!keptExactSample) {
          setStatus(
            `Saved as ${version}. The sample had expired on the server, so a new take was generated and kept. Press "Test voice" to hear it.`,
            "warn"
          );
        } else if (designDescChanged && !needsVoiceStep) {
          setStatus(
            `Saved as ${version}. Voice description saved — press "Generate a sample" and Save again to lock a new voice take.`,
            "ok"
          );
        } else if (plan.kind === "missing") {
          setStatus(`Saved as ${version}. ${plan.note}`, "warn");
        } else if (plan.kind !== "none") {
          setStatus(`Saved as ${version}. Press "Test voice" to hear the new voice.`, "ok");
        } else {
          setStatus(`Saved as ${version}.`, "ok");
        }
      } catch (err) {
        setStatus(`Not saved: ${explain(err)}`, "error");
      } finally {
        saving = false;
        els.wsSaveBtn.disabled = false;
      }
    });

    els.wsExportBtn.addEventListener("click", async () => {
      if (!selectedChar) return;
      els.wsExportBtn.disabled = true;
      setStatus("Preparing backup archive...", "busy");
      try {
        const { blob, filename } = await downloadCharacterZip(selectedChar.id);
        triggerBlobDownload(blob, filename);
        setStatus(`Downloaded ${filename}.`, "ok");
        logEvent(`Exported ${selectedChar.display_name} zip (${filename})`);
      } catch (err) {
        setStatus(`Export failed: ${explain(err)}`, "error");
      } finally {
        els.wsExportBtn.disabled = false;
      }
    });

    if (els.wsExportAllBtn) {
      els.wsExportAllBtn.addEventListener("click", async () => {
        els.wsExportAllBtn.disabled = true;
        setStatus("Preparing full character backup...", "busy");
        try {
          const { blob, filename } = await downloadAllCharactersZip();
          triggerBlobDownload(blob, filename);
          setStatus(`Downloaded ${filename}.`, "ok");
          logEvent(`Exported all characters (${filename})`);
        } catch (err) {
          setStatus(`Bulk export failed: ${explain(err)}`, "error");
        } finally {
          els.wsExportAllBtn.disabled = false;
        }
      });
    }

    if (els.wsImportBtn && els.wsImportInput) {
      els.wsImportBtn.addEventListener("click", () => {
        if (!confirmDiscard("Import characters from a backup")) return;
        els.wsImportInput.click();
      });
      els.wsImportInput.addEventListener("change", async () => {
        const file = els.wsImportInput.files?.[0];
        els.wsImportInput.value = "";
        if (!file) return;
        els.wsImportBtn.disabled = true;
        setStatus(`Inspecting ${file.name}...`, "busy");
        try {
          const preview = await importCharactersZip(file, {
            onConflict: "update",
            includeMemories: true,
            dryRun: true,
          });
          const willUpdate = Array.isArray(preview.will_update) ? preview.will_update : [];
          const willCreate = Array.isArray(preview.will_create) ? preview.will_create : [];
          const previewErrors = Array.isArray(preview.errors) ? preview.errors : [];
          const fmtErr = (e) => `${e.dir || "entry"}: ${e.error || "invalid"}`;

          if (willUpdate.length === 0 && willCreate.length === 0) {
            const errNames = previewErrors.map(fmtErr).join("; ");
            const msg = errNames || "No valid characters found in bundle.";
            setStatus(`Import failed: ${msg}`, "error");
            logEvent(`Import ${file.name} aborted: ${msg}`);
            return;
          }

          if (willUpdate.length > 0 || previewErrors.length > 0) {
            const lines = [`Import "${file.name}"?`];
            if (willUpdate.length > 0) {
              const names = willUpdate.map((c) => c.existing_name || c.name || c.slug).join(", ");
              lines.push("", `Replace existing (${willUpdate.length}): ${names}`);
            }
            if (willCreate.length > 0) {
              const names = willCreate.map((c) => c.name || c.slug).join(", ");
              lines.push("", `Create new (${willCreate.length}): ${names}`);
            }
            if (previewErrors.length > 0) {
              const badList = previewErrors.map((e) => `${e.dir || "entry"} (${e.error || "invalid"})`).join(", ");
              lines.push("", `Invalid entries to skip (${previewErrors.length}): ${badList}`);
            }
            if (!window.confirm(lines.join("\n"))) {
              setStatus("Import cancelled.", "warn");
              return;
            }
          }

          setStatus(`Importing ${file.name}...`, "busy");
          const res = await importCharactersZip(file, { onConflict: "update", includeMemories: true });
          fieldsDirty = false;
          const importedList = Array.isArray(res.characters) ? res.characters : [];
          const nextSelect =
            importedList.length === 1 && importedList[0].id
              ? importedList[0].id
              : (selectedChar && selectedChar.id) || (importedList[0] && importedList[0].id) || null;
          await refreshCatalog(nextSelect);

          const parts = [];
          if (res.created) parts.push(`${res.created} created`);
          if (res.updated) parts.push(`${res.updated} updated`);
          if (res.skipped) parts.push(`${res.skipped} skipped`);
          const errors = Array.isArray(res.errors) ? res.errors : [];
          const warnedChars = importedList.filter(
            (c) => Array.isArray(c.warnings) && c.warnings.length > 0
          );
          if (errors.length) {
            parts.push(`${errors.length} failed (${errors.map(fmtErr).join("; ")})`);
          }
          if (warnedChars.length) {
            const wSummary = warnedChars
              .map((c) => `${c.display_name || c.slug}: ${c.warnings.join("; ")}`)
              .join("; ");
            parts.push(`warnings: ${wSummary}`);
          }
          const summary = parts.length ? parts.join(", ") : "no changes";
          const tone = errors.length || warnedChars.length ? "warn" : "ok";
          setStatus(`Import complete: ${summary}.`, tone);
          logEvent(`Imported ${file.name}: ${summary}`);
        } catch (err) {
          setStatus(`Import failed: ${explain(err)}`, "error");
        } finally {
          els.wsImportBtn.disabled = false;
        }
      });
    }

    if (els.wsDeleteBtn) {
      els.wsDeleteBtn.addEventListener("click", async () => {
        if (!selectedChar || selectedChar.is_builtin) return;
        const label = activeVersion().name || selectedChar.display_name || selectedChar.slug;
        if (!window.confirm(`Delete "${label}"? It is removed from your characters.`)) {
          return;
        }
        els.wsDeleteBtn.disabled = true;
        setStatus("Deleting...", "busy");
        try {
          await archiveCharacter(selectedChar.id, selectedChar.row_version);
          selectedChar = null;
          fieldsDirty = false;
          logEvent(`Deleted character ${label}`);
          await refreshCatalog();
          setStatus(`${label} was deleted.`, "ok");
        } catch (err) {
          setStatus(`Could not delete ${label}: ${explain(err)}`, "error");
        } finally {
          els.wsDeleteBtn.disabled = false;
        }
      });
    }

    if (els.wsMemoryAddBtn && els.wsMemoryInput) {
      const addMemory = async () => {
        if (!selectedChar) return;
        const fact = els.wsMemoryInput.value.trim();
        if (!fact) {
          setLocalStatus(ui.memoryStatus, "Type the fact to remember first.", "warn");
          els.wsMemoryInput.focus();
          return;
        }
        const pid = typeof getProfileId === "function" ? getProfileId() : "family";
        try {
          await createCharacterMemory(selectedChar.id, { fact_text: fact, profile_id: pid });
          els.wsMemoryInput.value = "";
          await loadMemories(selectedChar.id);
          setLocalStatus(ui.memoryStatus, "Memory added.", "ok");
          logEvent(`Added caller memory for ${selectedChar.display_name}`);
        } catch (err) {
          setLocalStatus(ui.memoryStatus, `Could not add that memory: ${explain(err)}`, "error");
        }
      };
      els.wsMemoryAddBtn.addEventListener("click", addMemory);
      els.wsMemoryInput.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter") {
          ev.preventDefault();
          addMemory();
        }
      });
    }

    if (els.wsDreamBtn) {
      els.wsDreamBtn.addEventListener("click", async () => {
        if (!selectedChar) return;
        const pid = typeof getProfileId === "function" ? getProfileId() : "family";
        els.wsDreamBtn.disabled = true;
        setLocalStatus(ui.memoryStatus, "Reading recent conversations...", "busy");
        try {
          const res = await dreamCharacterMemories(selectedChar.id, pid);
          await loadMemories(selectedChar.id);
          if (res.skipped) {
            setLocalStatus(
              ui.memoryStatus,
              DREAM_SKIP_REASONS[res.reason] || "Nothing was learned this time.",
              "warn"
            );
          } else if (res.deferred) {
            setLocalStatus(ui.memoryStatus, "The language model is busy. Try again in a moment.", "warn");
          } else if (res.error) {
            setLocalStatus(ui.memoryStatus, `Could not read the conversations: ${res.error}`, "error");
          } else {
            const addedCount = Array.isArray(res.added) ? res.added.length : 0;
            const turns = res.turns_scanned || 0;
            const summary =
              addedCount > 0
                ? `Learned ${addedCount} new ${addedCount === 1 ? "memory" : "memories"} from ${turns} recent ${turns === 1 ? "exchange" : "exchanges"}.`
                : `Read ${turns} recent ${turns === 1 ? "exchange" : "exchanges"} and found nothing new worth remembering.`;
            setLocalStatus(ui.memoryStatus, summary, "ok");
            logEvent(`${selectedChar.display_name}: ${summary}`);
          }
        } catch (err) {
          setLocalStatus(ui.memoryStatus, `Could not learn from recent calls: ${explain(err)}`, "error");
        } finally {
          els.wsDreamBtn.disabled = false;
        }
      });
    }

    els.wsCallNowBtn.addEventListener("click", () => {
      if (!selectedChar) return;
      if (isDirty() && !window.confirm("The call uses the last saved version. Your unsaved changes stay here. Call now?")) {
        return;
      }
      sendJson({ type: "set_config", character_id: selectedChar.id });
      onCallCharacter?.(selectedChar);
    });

    const guidedCtrl = createGuidedCreatorController({
      getVoiceCatalog: () => voiceCatalog,
      logEvent,
      onComplete: async ({ mode, targetCharacterId, sessionId, draft, media, skippedEarly, setProgress }) => {
        if (mode === "rebuild" && selectedChar && selectedChar.id === targetCharacterId) {
          if (designObjectUrl) {
            URL.revokeObjectURL(designObjectUrl);
            designObjectUrl = null;
          }
          designSample = null;
          pendingTtsProsody =
            draft.tts_prosody && typeof draft.tts_prosody === "object" ? { ...draft.tts_prosody } : {};
          pendingProsodyOrder = Object.keys(pendingTtsProsody);
          activateOnNextSave = true;
          pendingGuidedRebuildSessionId = sessionId || null;

          els.wsName.value = draft.name || "";
          els.wsTagline.value = draft.tagline || "";
          els.wsBadge.value = draft.badge || "";
          els.wsGreeting.value = draft.greeting || "";
          els.wsSystemPrompt.value = draft.system_prompt || "";
          if (ui.tags) {
            ui.tags.value = Array.isArray(draft.tags) ? draft.tags.join(", ") : "";
          }
          if (ui.starterHooks) {
            ui.starterHooks.value = Array.isArray(draft.starter_hooks) ? draft.starter_hooks.join("\n") : "";
          }
          if (ui.dynamicMood) {
            if (typeof draft.dynamic_emotion_instruct === "boolean") {
              ui.dynamicMood.checked = draft.dynamic_emotion_instruct;
              dynamicMoodTouched = true;
            } else {
              ui.dynamicMood.checked = false;
              dynamicMoodTouched = false;
            }
          }
          if (ui.llmTemperature) {
            ui.llmTemperature.value =
              typeof draft.llm_temperature === "number" && Number.isFinite(draft.llm_temperature)
                ? String(draft.llm_temperature)
                : "";
          }
          if (els.wsAppearanceSummary) {
            els.wsAppearanceSummary.value = draft.appearance_summary || "";
          }
          if (els.wsShowOwnPortrait) {
            els.wsShowOwnPortrait.checked = draft.show_own_portrait !== false;
          }
          if (els.wsDumbMode) {
            els.wsDumbMode.checked = !!draft.dumb_mode;
          }
          els.wsTtsInstruct.value = draft.tts_instruct || "";
          if (ui.voiceDesc) {
            ui.voiceDesc.value = draft.voice_design_description || draft.tts_instruct || "";
          }
          if (typeof draft.speech_speed === "number" && Number.isFinite(draft.speech_speed)) {
            els.wsSpeed.value = draft.speech_speed;
          }
          if (
            typeof draft.speech_pitch_semitones === "number" &&
            Number.isFinite(draft.speech_pitch_semitones) &&
            els.wsPitch
          ) {
            els.wsPitch.value = draft.speech_pitch_semitones;
          }
          if (draft.voice_fx_preset && els.wsVoiceFx) {
            els.wsVoiceFx.value = draft.voice_fx_preset;
          }

          if (media && media.portrait_sha256 && media.portrait_sha256 !== activeVersion().primary_portrait_sha256) {
            pendingPortraitB64 = null;
            pendingPortraitSha = media.portrait_sha256;
            pendingFullFrameSha = media.full_frame_sha256 || null;
            pendingPortraitCrop = media.portrait_crop || null;
            handCropFile = null;
            syncAdjustFraming();
            if (els.wsPortraitPreview && media.portrait_url) {
              els.wsPortraitPreview.src = media.portrait_url;
              els.wsPortraitPreview.classList.remove("hidden");
            }
            if (els.wsPortraitEmpty) els.wsPortraitEmpty.classList.add("hidden");
          }

          if (media && media.voice_ref_sha256 && media.voice_ref_sha256 !== activeVersion().voice_ref_sha256) {
            pendingVoiceRefSha = media.voice_ref_sha256;
            pendingVoiceUrl = media.voice_url || `/api/blobs/${media.voice_ref_sha256}`;
            pendingVoiceTranscript = media.voice_transcript || "";
            pendingVoiceInfo = "imported during guided rebuild";
            pendingVoiceFromLook = false;
          }

          const desiredSource =
            draft.voice_source === "clone" || draft.voice_source === "design"
              ? draft.voice_source
              : "builtin";
          selectedSource = desiredSource;
          renderSpeakerOptions(draft.voice || "default");
          renderVoice();
          renderMetaSummary();
          renderWorkshopProsodySliders();
          renderTuningSummary();
          renderDeliverySummary();
          markDirty();
          const designHint =
            desiredSource === "design"
              ? " Generate a voice sample under Design from a description, then press Save."
              : " Review the populated Character Studio fields below, test the voice, then press Save.";
          setStatus(
            `${draft.summary || `Populated ${draft.name} from guided session`}${designHint}`,
            "ok"
          );
          logEvent(`Guided rebuild populated ${draft.name} (${sessionId})`);
          return;
        }

        setProgress?.("Creating character in Character Studio...");
        let created = await createCharacter({
          name: draft.name,
          tagline: draft.tagline,
          badge: draft.badge,
          greeting: draft.greeting,
          system_prompt: draft.system_prompt,
          appearance_summary: draft.appearance_summary,
          show_own_portrait: draft.show_own_portrait !== false,
          dumb_mode: !!draft.dumb_mode,
          voice_mode: "custom_voice",
          voice_id: draft.voice || "default",
          tts_instruct: draft.tts_instruct || "",
          voice_design_description: draft.voice_design_description || "",
          speech_speed: typeof draft.speech_speed === "number" ? draft.speech_speed : 1.0,
          speech_pitch_semitones:
            typeof draft.speech_pitch_semitones === "number" ? draft.speech_pitch_semitones : 0.0,
          voice_fx_preset: draft.voice_fx_preset || "none",
          tts_prosody:
            draft.tts_prosody && typeof draft.tts_prosody === "object" ? draft.tts_prosody : undefined,
          llm_temperature:
            typeof draft.llm_temperature === "number" && Number.isFinite(draft.llm_temperature)
              ? draft.llm_temperature
              : undefined,
          dynamic_emotion_instruct:
            typeof draft.dynamic_emotion_instruct === "boolean"
              ? draft.dynamic_emotion_instruct
              : undefined,
          tags: Array.isArray(draft.tags) ? draft.tags : [],
          starter_hooks: Array.isArray(draft.starter_hooks) ? draft.starter_hooks : [],
          primary_portrait_sha256: (media && media.portrait_sha256) || undefined,
          full_frame_sha256: (media && media.full_frame_sha256) || undefined,
          portrait_crop: (media && media.portrait_crop) || undefined,
          voice_ref_sha256: (media && media.voice_ref_sha256) || undefined,
          voice_ref_text: (media && media.voice_transcript) || "",
          guided_session_id: sessionId || undefined,
          raw_idea_text: draft.summary || "",
          change_note: skippedEarly
            ? "Created via Guided Creator (skipped ahead)"
            : "Created via Guided Creator",
        });

        let voiceNotice = created.voice_notice || "";
        const cloneOk = voiceCatalog.clone.available !== false;
        const designOk = voiceCatalog.design.available !== false;
        if (draft.voice_source === "clone" && media && media.voice_ref_sha256 && cloneOk) {
          setProgress?.("Cloning voice from your recording...");
          try {
            created = await registerCharacterVoice(created.id, {
              row_version: created.row_version,
              voice_name: `${created.slug}_${media.voice_ref_sha256.slice(0, 6)}`,
              voice_ref_sha256: media.voice_ref_sha256,
              ref_text: media.voice_transcript || "",
              register_on_heylook: true,
            });
          } catch (err) {
            voiceNotice = `Voice clone could not be registered (${explain(err)}); using built-in speaker ${speakerLabel(draft.voice)}.`;
          }
        } else if (draft.voice_source === "design" && designOk && cloneOk) {
          setProgress?.("Designing and registering custom voice...");
          try {
            created = await designCharacterVoice(created.id, {
              instruct: draft.voice_design_description || draft.tts_instruct || "",
              sample_text: draft.greeting || "",
              lock_to_base: true,
              row_version: created.row_version,
              expand_short_sample: true,
            });
          } catch (err) {
            voiceNotice = `Custom designed voice failed (${explain(err)}); using built-in speaker ${speakerLabel(draft.voice)}.`;
          }
        }

        fieldsDirty = false;
        await refreshCatalog(created.id);
        sendJson({ type: "set_config", character_id: created.id });
        onCharacterActivated?.(created);
        logEvent(`Guided creator built ${created.display_name} (${sessionId})`);
        if (voiceNotice) {
          setStatus(`${created.display_name} created! ${voiceNotice}`, "warn");
        } else {
          setStatus(
            `${draft.summary || `Created ${created.display_name}`} Every Character Studio attribute is populated and saved.`,
            "ok"
          );
        }
      },
    });
    guidedCtrl.bindEvents();

    const openNewGuided = () => {
      if (!confirmDiscard("Open Guided Creator for a new character")) return;
      closeNewForm();
      guidedCtrl.open({ mode: "create" });
    };
    if (ui.guidedNewBtn) ui.guidedNewBtn.addEventListener("click", openNewGuided);
    if (ui.emptyGuidedBtn) ui.emptyGuidedBtn.addEventListener("click", openNewGuided);
    if (ui.guidedRebuildBtn) {
      ui.guidedRebuildBtn.addEventListener("click", () => {
        if (!selectedChar) return;
        if (!confirmDiscard("Launch Guided Rebuild (replaces current form fields once completed)")) {
          return;
        }
        const curVer = activeVersion();
        guidedCtrl.open({
          mode: "rebuild",
          seed: {
            targetCharacterId: selectedChar.id,
            nameHint: els.wsName.value.trim(),
            idea: (els.wsIdeaInput && els.wsIdeaInput.value.trim()) || els.wsTagline.value.trim(),
            portraitSha: pendingPortraitSha || curVer.primary_portrait_sha256 || null,
            portraitUrl:
              (els.wsPortraitPreview &&
                !els.wsPortraitPreview.classList.contains("hidden") &&
                els.wsPortraitPreview.getAttribute("src")) ||
              selectedChar.portrait_url ||
              null,
            portraitB64: pendingPortraitB64 || null,
            fullFrameSha: pendingFullFrameSha || null,
            portraitCrop: pendingPortraitCrop || null,
            voiceRefSha: pendingVoiceRefSha || curVer.voice_ref_sha256 || null,
            voiceUrl:
              pendingVoiceUrl ||
              (curVer.voice_ref_sha256 ? `/api/blobs/${curVer.voice_ref_sha256}` : null),
            voiceTranscript: pendingVoiceTranscript || curVer.voice_ref_text || "",
            voiceReceipt: pendingVoiceInfo || formatVoiceIngestReceipt(curVer.voice_ref_meta) || "",
            useVoiceClip: selectedSource === "clone",
          },
        });
      });
    }
    if (ui.conversationsDeleteAllBtn) {
      ui.conversationsDeleteAllBtn.addEventListener("click", async () => {
        if (!selectedChar) return;
        const pid = typeof getProfileId === "function" ? getProfileId() : "family";
        const ok = await confirmAction({
          title: `Delete all saved conversations with ${selectedChar.display_name}?`,
          message:
            "Every saved conversation transcript and turn metric with this character for the active profile will be permanently erased. Saved memories are kept.",
          confirmLabel: "Delete all",
        });
        if (!ok) return;
        try {
          const res = await deleteSavedSessions({ profileId: pid, characterId: selectedChar.id });
          await loadConversations(selectedChar.id);
          onConversationsChanged?.();
          setLocalStatus(
            ui.conversationsStatus,
            `Deleted ${res.deleted_sessions || 0} saved conversation(s).`,
            "ok"
          );
        } catch (err) {
          setLocalStatus(
            ui.conversationsStatus,
            `Could not delete saved conversations: ${explain(err)}`,
            "error"
          );
        }
      });
    }
  }

  return {
    bindEvents,
    refreshCatalog,
    reloadMemories: () => (selectedChar ? loadMemories(selectedChar.id) : Promise.resolve()),
    reloadConversations: () => (selectedChar ? loadConversations(selectedChar.id) : Promise.resolve()),
  };
}
