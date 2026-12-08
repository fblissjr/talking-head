import {
  activateCharacterVersion,
  archiveCharacter,
  auditionCharacterVoice,
  createCharacter,
  createCharacterMemory,
  designCharacterVoice,
  draftCharacterIdea,
  dreamCharacterMemories,
  exportCharacterBundle,
  fetchCharacter,
  fetchCharacterMemories,
  fetchCharacters,
  fetchCharacterVersions,
  fetchVoiceCatalog,
  ingestMediaFile,
  patchCharacter,
  patchMemory,
  previewDesignedVoice,
  registerCharacterVoice,
} from "./api.js";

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
 * Choosing a built-in speaker is an ordinary form field: it is kept by Save. Cloning and
 * designing register audio with the speech server, so each is its own explicit action that
 * takes effect immediately and leaves unsaved text edits in the form untouched.
 * Save never sends a voice source the user did not pick here.
 */

const FALLBACK_CATALOG = {
  reachable: false,
  default_voice: "default",
  builtin: { available: true, model: null, voices: [], verified: false, supports_style: true, max_style_chars: 512 },
  clone: { available: false, model: null, reason: "Voice options could not be loaded." },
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
function referenceKindOf(v) {
  if (!v) return null;
  const tagged = v.extras && v.extras.voice_source;
  if (tagged === "description") return "design";
  if (tagged === "recording") return "clone";
  // Versions saved before the source was recorded: designed voices carry "_vd_" in their name.
  if (v.voice_mode === "cloned_voice" && /_vd_/.test(v.voice_id || "")) return "design";
  if (v.voice_ref_sha256) return "clone";
  return v.voice_mode === "cloned_voice" ? "clone" : null;
}

export function createWorkshopController({ els, sendJson, logEvent, getProfileId, onCastUpdated, onCallCharacter }) {
  // Elements added with the voice rework are looked up here; main.js keeps the original map.
  const ui = {
    newForm: byId("ws-new-form"),
    newName: byId("ws-new-name"),
    newIdea: byId("ws-new-idea"),
    newCreateBtn: byId("ws-new-create-btn"),
    newCancelBtn: byId("ws-new-cancel-btn"),
    newStatus: byId("ws-new-status"),
    emptyState: byId("ws-empty-state"),
    editorCard: byId("ws-editor-card"),
    memoriesCard: byId("ws-memories-card"),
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
    builtinNote: byId("ws-builtin-note"),
    cloneUnavailable: byId("ws-clone-unavailable"),
    cloneOnFile: byId("ws-clone-onfile"),
    cloneOnFileText: byId("ws-clone-onfile-text"),
    cloneOnFileAudio: byId("ws-clone-onfile-audio"),
    cloneSwitchBtn: byId("ws-clone-switch-btn"),
    cloneFileLabel: byId("ws-clone-file-label"),
    cloneFileInput: byId("ws-clone-file-input"),
    clonePendingAudio: byId("ws-clone-pending-audio"),
    designUnavailable: byId("ws-design-unavailable"),
    designOnFile: byId("ws-design-onfile"),
    designOnFileText: byId("ws-design-onfile-text"),
    designOnFileAudio: byId("ws-design-onfile-audio"),
    designSwitchBtn: byId("ws-design-switch-btn"),
    voiceDesc: byId("ws-voice-desc"),
    designHint: byId("ws-design-hint"),
    designAudio: byId("ws-design-audio"),
    deliverySummary: byId("ws-delivery-summary"),
  };

  let catalog = [];
  let voiceCatalog = FALLBACK_CATALOG;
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
  let designSample = null; // { id, description } for the sample currently in the player
  let auditionObjectUrl = null;
  let designObjectUrl = null;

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

  function isDirty() {
    return fieldsDirty || builtinChoiceIsPending();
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
      empty.textContent = 'No characters yet. Press "New character" to make the first one.';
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

  /** Reload the cast list (and the Call view's cast strip) without touching the open form. */
  async function reloadCastList() {
    const data = await fetchCharacters();
    catalog = Array.isArray(data.characters) ? data.characters : [];
    renderGrid();
    onCastUpdated?.(catalog);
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

  function showEditor(hasCharacter) {
    if (ui.emptyState) ui.emptyState.classList.toggle("hidden", hasCharacter);
    [ui.editorCard, ui.memoriesCard, ui.historyCard].forEach((card) => {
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
      await selectCharacter(targetId);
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

  function clearPendingMedia() {
    pendingPortraitB64 = null;
    pendingPortraitSha = null;
    pendingFullFrameSha = null;
    pendingPortraitCrop = null;
    if (els.wsIngestPanel) els.wsIngestPanel.classList.add("hidden");
    if (els.wsIngestCandidates) els.wsIngestCandidates.innerHTML = "";
  }

  function clearPendingVoice() {
    pendingVoiceRefSha = null;
    pendingVoiceUrl = null;
    pendingVoiceTranscript = "";
    designSample = null;
    if (ui.designAudio) {
      ui.designAudio.pause();
      ui.designAudio.classList.add("hidden");
    }
  }

  async function selectCharacter(charId) {
    const char = await fetchCharacter(charId);
    selectedChar = char;
    fieldsDirty = false;
    clearPendingMedia();
    clearPendingVoice();
    if (els.wsAuditionAudio) {
      els.wsAuditionAudio.pause();
      els.wsAuditionAudio.classList.add("hidden");
    }
    const v = char.active_version || {};

    els.wsName.value = v.name || "";
    els.wsTagline.value = v.tagline || "";
    els.wsGreeting.value = v.greeting || "";
    els.wsBadge.value = v.badge || "CUSTOM · LIVE";
    els.wsSystemPrompt.value = v.system_prompt || "";
    if (els.wsDumbMode) els.wsDumbMode.checked = !!(v.extras && v.extras.dumb_mode);
    els.wsTtsInstruct.value = v.tts_instruct || "";
    els.wsSpeed.value = v.speech_speed ?? 1.0;
    if (els.wsPitch) els.wsPitch.value = v.speech_pitch_semitones ?? 0.0;
    if (els.wsVoiceFx) els.wsVoiceFx.value = v.voice_fx_preset || "none";
    if (els.wsIdeaInput) els.wsIdeaInput.value = "";
    if (ui.voiceDesc) ui.voiceDesc.value = referenceKindOf(v) === "design" ? v.tts_instruct || "" : "";

    if (char.portrait_url) {
      els.wsPortraitPreview.src = char.portrait_url;
      els.wsPortraitPreview.classList.remove("hidden");
    } else {
      els.wsPortraitPreview.removeAttribute("src");
      els.wsPortraitPreview.classList.add("hidden");
    }

    showEditor(true);
    renderHeader();
    renderGrid();
    selectedSource = savedSourceOf(v);
    renderVoice({ resetSpeaker: true });
    renderDeliverySummary();
    renderDirty();
    await Promise.all([loadVersions(char.id), loadMemories(char.id)]);
    setStatus("Ready");
    setLocalStatus(ui.memoryStatus, "");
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

  function renderOnFile({ kind, box, textEl, audioEl, switchBtn, inUseText, onFileText }) {
    if (!box) return;
    const v = activeVersion();
    const refKind = referenceKindOf(v);
    const inUse = savedSourceOf(v) === kind;
    const onFile = !inUse && refKind === kind && !!v.voice_ref_sha256;
    box.classList.toggle("hidden", !(inUse || onFile));
    if (!(inUse || onFile)) return;
    textEl.textContent = inUse
      ? v.voice_ref_sha256
        ? inUseText
        : "In use. This voice is registered on the speech server; no audio for it is stored here."
      : onFileText;
    setAudioSource(audioEl, v.voice_ref_sha256 ? `/api/blobs/${v.voice_ref_sha256}` : null);
    switchBtn.classList.toggle("hidden", !onFile);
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
    const styleOk = builtin.supports_style !== false;
    els.wsTtsInstruct.disabled = !styleOk;
    els.wsTtsInstruct.maxLength = builtin.max_style_chars || 512;
    if (ui.styleField) ui.styleField.classList.toggle("is-disabled", !styleOk);
    const notes = [];
    if (!builtin.voices || builtin.voices.length === 0) {
      notes.push(
        voiceCatalog.reachable
          ? "The speech model did not list its speakers, so only the default voice is offered."
          : "The speech server could not be reached, so only the default voice is offered. Reopen the Workshop once it is running to see every speaker."
      );
    }
    if (!styleOk) notes.push("This speech model ignores a speaking style.");
    if (ui.builtinNote) {
      ui.builtinNote.textContent = notes.join(" ");
      ui.builtinNote.classList.toggle("hidden", notes.length === 0);
    }

    // Clone panel.
    const cloneOk = voiceCatalog.clone.available !== false;
    if (ui.cloneUnavailable) {
      ui.cloneUnavailable.textContent = cloneOk
        ? ""
        : `${voiceCatalog.clone.reason || "Voice cloning is not available."} Cloning needs it, so this option cannot be used right now.`;
      ui.cloneUnavailable.classList.toggle("hidden", cloneOk);
    }
    renderOnFile({
      kind: "clone",
      box: ui.cloneOnFile,
      textEl: ui.cloneOnFileText,
      audioEl: ui.cloneOnFileAudio,
      switchBtn: ui.cloneSwitchBtn,
      inUseText: "In use. This is the recording the voice was cloned from:",
      onFileText: "A recording is already on file for this character, but it is not the voice in use:",
    });
    if (ui.cloneSwitchBtn) ui.cloneSwitchBtn.disabled = !cloneOk;
    if (ui.cloneFileInput) ui.cloneFileInput.disabled = !cloneOk;
    if (ui.cloneFileLabel) ui.cloneFileLabel.classList.toggle("is-disabled", !cloneOk);
    if (els.wsIngestVoiceRow) els.wsIngestVoiceRow.classList.toggle("hidden", !pendingVoiceRefSha);
    if (pendingVoiceRefSha) setAudioSource(ui.clonePendingAudio, pendingVoiceUrl);
    if (els.wsCloneVoiceBtn) els.wsCloneVoiceBtn.disabled = !cloneOk || !pendingVoiceRefSha;

    // Design panel.
    const designOk = voiceCatalog.design.available !== false;
    if (ui.designUnavailable) {
      ui.designUnavailable.textContent = designOk
        ? ""
        : `${voiceCatalog.design.reason || "Voice design is not available."} Designing needs it, so this option cannot be used right now.`;
      ui.designUnavailable.classList.toggle("hidden", designOk);
    }
    renderOnFile({
      kind: "design",
      box: ui.designOnFile,
      textEl: ui.designOnFileText,
      audioEl: ui.designOnFileAudio,
      switchBtn: ui.designSwitchBtn,
      inUseText: "In use. This is the sample the voice was made from:",
      onFileText: "A designed voice is already on file for this character, but it is not the voice in use:",
    });
    if (ui.designSwitchBtn) ui.designSwitchBtn.disabled = !(cloneOk && designOk);
    if (ui.voiceDesc) ui.voiceDesc.maxLength = voiceCatalog.design.max_description_chars || 512;
    if (els.wsVoicePreviewBtn) els.wsVoicePreviewBtn.disabled = !designOk;
    if (els.wsVoiceDesignBtn) els.wsVoiceDesignBtn.disabled = !designOk || !cloneOk || !designSample;
    if (ui.designHint) {
      ui.designHint.textContent = designSample
        ? "Like it? Keep it. Otherwise generate again for a different take."
        : "Generate a sample first.";
    }

    renderPendingVoice();
  }

  function renderPendingVoice() {
    if (!ui.voicePending) return;
    let msg = "";
    if (selectedChar && builtinChoiceIsPending()) {
      msg = `Not saved yet: switches to the built-in speaker ${speakerLabel(ui.speaker.value)} when you press Save.`;
    }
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
  }

  /** A voice action changed the saved character: adopt it without resetting unsaved text fields. */
  async function adoptVoiceChange(updated, message, kind = "ok") {
    selectedChar = { ...updated, memory_count: selectedChar ? selectedChar.memory_count : updated.memory_count };
    selectedSource = savedSourceOf(activeVersion());
    renderHeader();
    renderVoice({ resetSpeaker: true });
    setStatus(updated.voice_notice || message, updated.voice_notice ? "warn" : kind);
    await Promise.all([reloadCastList(), loadVersions(updated.id)]).catch(() => {});
  }

  async function runIngest(file, { forVoice }) {
    const framing = els.wsFramingSelect ? els.wsFramingSelect.value : "head_shoulders";
    setStatus(`Reading ${file.name}...`, "busy");
    const res = await ingestMediaFile(file, { framing, transcribe: true });
    const portraits = Array.isArray(res.portraits) ? res.portraits : [];

    if (!forVoice) {
      if (els.wsIngestCandidates) els.wsIngestCandidates.innerHTML = "";
      if (portraits.length > 0 && els.wsIngestPanel && els.wsIngestCandidates) {
        els.wsIngestPanel.classList.remove("hidden");
        const selectCandidate = (cand, btnEl) => {
          pendingPortraitB64 = null;
          pendingPortraitSha = cand.portrait_sha256;
          pendingFullFrameSha = cand.full_frame_sha256;
          pendingPortraitCrop = cand.crop_meta || null;
          els.wsPortraitPreview.src = cand.portrait_url;
          els.wsPortraitPreview.classList.remove("hidden");
          els.wsIngestCandidates.querySelectorAll(".ingest-thumb").forEach((el) => el.classList.remove("active"));
          if (btnEl) btnEl.classList.add("active");
          markDirty();
        };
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
          if (idx === 0) selectCandidate(cand, btn);
        });
      } else if (els.wsIngestPanel) {
        els.wsIngestPanel.classList.add("hidden");
      }
    }

    if (res.voice_clip) {
      pendingVoiceRefSha = res.voice_clip.voice_ref_sha256;
      pendingVoiceUrl = res.voice_clip.voice_url || `/api/blobs/${res.voice_clip.voice_ref_sha256}`;
      pendingVoiceTranscript = res.voice_clip.transcript || "";
      if (els.wsVoiceClipInfo) {
        const heard = pendingVoiceTranscript ? ` It says: "${pendingVoiceTranscript}"` : "";
        els.wsVoiceClipInfo.textContent = `Found ${res.voice_clip.duration_s} s of clear speech in ${file.name}.${heard} Listen, then use it:`;
      }
    } else if (forVoice) {
      pendingVoiceRefSha = null;
      pendingVoiceUrl = null;
      pendingVoiceTranscript = "";
    }
    renderVoice();

    if (forVoice) {
      if (res.voice_clip) {
        setStatus('Recording ready. Listen to it under "Clone from a recording", then press "Use this recording as the voice".', "ok");
      } else {
        setStatus(`No clear speech was found in ${file.name}. Try a clip with one person talking and no music.`, "error");
      }
    } else {
      const bits = [];
      if (portraits.length) bits.push(`${portraits.length} portrait option${portraits.length === 1 ? "" : "s"} found; pick one and press Save`);
      if (res.voice_clip) bits.push('a voice recording was found too (see Voice, "Clone from a recording")');
      setStatus(bits.length ? `${bits.join(". Also, ")}.`.replace(/^./, (ch) => ch.toUpperCase()) : "Nothing usable was found in that file.", bits.length ? "ok" : "error");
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
      btn.title = "Stop using this memory";
      btn.addEventListener("click", async () => {
        try {
          await patchMemory(m.id, { row_version: m.row_version, active: false });
          await loadMemories(charId);
          setLocalStatus(ui.memoryStatus, "Memory removed.", "ok");
        } catch (err) {
          setLocalStatus(ui.memoryStatus, `Could not remove that memory: ${explain(err)}`, "error");
        }
      });
      row.append(txt, btn);
      els.wsMemoriesList.appendChild(row);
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
            setStatus(
              updated.voice_notice || `Version ${v.version_num} is current again.`,
              updated.voice_notice ? "warn" : "ok"
            );
            logEvent(`Restored v${v.version_num} of ${updated.display_name}`);
          } catch (err) {
            setStatus(`Could not restore that version: ${explain(err)}`, "error");
          }
        });
        row.appendChild(btn);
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
    // Plain form fields: anything typed here is kept by Save.
    [els.wsName, els.wsTagline, els.wsGreeting, els.wsBadge, els.wsSystemPrompt, els.wsTtsInstruct].forEach((el) => {
      if (el) el.addEventListener("input", markDirty);
    });
    if (els.wsDumbMode) els.wsDumbMode.addEventListener("change", markDirty);
    [els.wsSpeed, els.wsPitch, els.wsVoiceFx].forEach((el) => {
      if (!el) return;
      el.addEventListener("input", () => {
        markDirty();
        renderDeliverySummary();
      });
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

    els.wsPortraitInput.addEventListener("change", () => {
      const file = els.wsPortraitInput.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        pendingPortraitB64 = reader.result;
        pendingPortraitSha = null;
        pendingFullFrameSha = null;
        pendingPortraitCrop = null;
        els.wsPortraitPreview.src = pendingPortraitB64;
        els.wsPortraitPreview.classList.remove("hidden");
        markDirty();
        setStatus("New portrait ready. Press Save to keep it.", "ok");
      };
      reader.onerror = () => setStatus("That image could not be read. Try another file.", "error");
      reader.readAsDataURL(file);
      els.wsPortraitInput.value = "";
    });

    if (els.wsMediaInput) {
      els.wsMediaInput.addEventListener("change", async () => {
        const file = els.wsMediaInput.files?.[0];
        if (!file) return;
        try {
          await runIngest(file, { forVoice: false });
        } catch (err) {
          setStatus(`Could not import ${file.name}: ${explain(err)}`, "error");
        } finally {
          els.wsMediaInput.value = "";
        }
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

    if (els.wsCloneVoiceBtn) {
      els.wsCloneVoiceBtn.addEventListener("click", async () => {
        if (!selectedChar || !pendingVoiceRefSha) return;
        els.wsCloneVoiceBtn.disabled = true;
        setStatus("Cloning the voice from your recording...", "busy");
        try {
          const updated = await registerCharacterVoice(selectedChar.id, {
            row_version: selectedChar.row_version,
            voice_name: `${selectedChar.slug}_${pendingVoiceRefSha.slice(0, 6)}`,
            voice_ref_sha256: pendingVoiceRefSha,
            ref_text: pendingVoiceTranscript,
            register_on_heylook: true,
          });
          pendingVoiceRefSha = null;
          pendingVoiceUrl = null;
          pendingVoiceTranscript = "";
          logEvent(`Cloned voice ${updated.active_version?.voice_id} for ${updated.display_name}`);
          await adoptVoiceChange(updated, 'Done. This character now speaks in the cloned voice. Press "Test voice" to hear it.');
        } catch (err) {
          setStatus(`Cloning failed, so the voice was not changed: ${explain(err)}`, "error");
          renderVoice();
        }
      });
    }

    const bindSwitchBack = (btn, label) => {
      if (!btn) return;
      btn.addEventListener("click", async () => {
        if (!selectedChar) return;
        btn.disabled = true;
        setStatus(`Switching to the ${label} voice...`, "busy");
        try {
          const updated = await patchCharacter(selectedChar.id, {
            row_version: selectedChar.row_version,
            voice_mode: "cloned_voice",
            change_note: `Switched to the ${label} voice`,
          });
          await adoptVoiceChange(updated, `Done. This character now speaks in the ${label} voice.`);
        } catch (err) {
          setStatus(`Could not switch voices: ${explain(err)}`, "error");
          renderVoice();
        }
      });
    };
    bindSwitchBack(ui.cloneSwitchBtn, "recorded");
    bindSwitchBack(ui.designSwitchBtn, "designed");

    if (els.wsDraftBtn && els.wsIdeaInput) {
      els.wsDraftBtn.addEventListener("click", async () => {
        const idea = els.wsIdeaInput.value.trim();
        if (!idea) {
          setStatus("Type a short description first, then press Draft with AI.", "warn");
          els.wsIdeaInput.focus();
          return;
        }
        els.wsDraftBtn.disabled = true;
        setStatus("Writing a draft...", "busy");
        try {
          const res = await draftCharacterIdea({
            idea,
            transcript: pendingVoiceTranscript,
            current_name: els.wsName.value.trim(),
          });
          const d = res.draft || {};
          if (d.name) els.wsName.value = d.name;
          if (d.tagline) els.wsTagline.value = d.tagline;
          if (d.badge) els.wsBadge.value = d.badge;
          if (d.greeting) els.wsGreeting.value = d.greeting;
          if (d.tts_instruct) els.wsTtsInstruct.value = d.tts_instruct;
          if (d.system_prompt) els.wsSystemPrompt.value = d.system_prompt;
          markDirty();
          setStatus("Draft written into the fields above. Read it over, then press Save to keep it.", "ok");
          logEvent(`Drafted character persona from "${idea.slice(0, 48)}"`);
        } catch (err) {
          setStatus(`The draft failed and nothing was changed: ${explain(err)}`, "error");
        } finally {
          els.wsDraftBtn.disabled = false;
        }
      });
    }

    if (els.wsAuditionBtn && els.wsAuditionAudio) {
      els.wsAuditionBtn.addEventListener("click", async () => {
        if (!selectedChar) return;
        const payload = {
          text: els.wsGreeting.value.trim(),
          speech_speed: parseFloat(els.wsSpeed.value) || 1.0,
          speech_pitch_semitones: els.wsPitch ? parseFloat(els.wsPitch.value) || 0.0 : 0.0,
          voice_fx_preset: els.wsVoiceFx ? els.wsVoiceFx.value : "none",
        };
        // Test what the form shows for a built-in voice (so speakers can be tried before
        // saving); otherwise the saved voice, resolved by the server exactly as a call does.
        let what = describeSavedVoice(activeVersion()).text;
        if (selectedSource === "builtin") {
          payload.voice_mode = "custom_voice";
          payload.voice_id = ui.speaker.value || "default";
          payload.tts_instruct = els.wsTtsInstruct.value.trim();
          what = `Built-in speaker: ${speakerLabel(ui.speaker.value)}${builtinChoiceIsPending() ? " (not saved yet)" : ""}`;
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

    if (els.wsVoicePreviewBtn && ui.designAudio) {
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
          });
          designSample = { id: sampleId, description };
          designObjectUrl = await playBlob(ui.designAudio, blob, designObjectUrl);
          setStatus('Sample ready. Press "Keep this voice" to use it, or generate another take.', "ok");
        } catch (err) {
          setStatus(`Could not generate a sample: ${explain(err)}`, "error");
        } finally {
          renderVoice();
        }
      });
    }

    if (els.wsVoiceDesignBtn) {
      els.wsVoiceDesignBtn.addEventListener("click", async () => {
        if (!selectedChar || !designSample) return;
        els.wsVoiceDesignBtn.disabled = true;
        setStatus("Saving the designed voice...", "busy");
        try {
          const updated = await designCharacterVoice(selectedChar.id, {
            instruct: designSample.description,
            sample_text: (els.wsGreeting?.value || "").trim(),
            lock_to_base: true,
            row_version: selectedChar.row_version,
            sample_id: designSample.id,
          });
          designSample = null;
          if (ui.designAudio) ui.designAudio.classList.add("hidden");
          logEvent(`Designed voice ${updated.active_version?.voice_id} for ${updated.display_name}`);
          const exact = updated.kept_previewed_sample !== false;
          await adoptVoiceChange(
            updated,
            exact
              ? 'Done. This character now speaks in the voice you just heard. Press "Test voice" to hear a line.'
              : 'The sample had expired on the server, so a new take was generated and kept. Press "Test voice" to hear it; design again if you prefer a different one.',
            exact ? "ok" : "warn"
          );
        } catch (err) {
          setStatus(`Could not keep the designed voice, so nothing was changed: ${explain(err)}`, "error");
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
        try {
          if (idea) {
            setLocalStatus(ui.newStatus, "Writing a first draft...", "busy");
            try {
              const res = await draftCharacterIdea({ idea, transcript: "", current_name: name });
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
            tts_instruct: (draft && draft.tts_instruct) || "",
            system_prompt: (draft && draft.system_prompt) || `You are ${name}.${idea ? ` ${idea}` : ""}`,
            raw_idea_text: idea,
            change_note: "Created in Workshop",
          });
          logEvent(`Created character ${created.display_name}`);
          closeNewForm();
          fieldsDirty = false;
          await refreshCatalog(created.id);
          if (draftError) {
            setStatus(
              `${name} was created, but the AI draft failed (${draftError}). Write the personality yourself, or try "Draft with AI".`,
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
      if (!selectedChar) return;
      if (!els.wsName.value.trim()) {
        setStatus("A character needs a name before it can be saved.", "warn");
        els.wsName.focus();
        return;
      }
      els.wsSaveBtn.disabled = true;
      setStatus("Saving...", "busy");
      try {
        const payload = {
          row_version: selectedChar.row_version,
          name: els.wsName.value.trim(),
          tagline: els.wsTagline.value.trim(),
          greeting: els.wsGreeting.value.trim(),
          badge: els.wsBadge.value.trim(),
          system_prompt: els.wsSystemPrompt.value,
          dumb_mode: els.wsDumbMode ? !!els.wsDumbMode.checked : false,
          speech_speed: parseFloat(els.wsSpeed.value) || 1.0,
          speech_pitch_semitones: els.wsPitch ? parseFloat(els.wsPitch.value) || 0.0 : 0.0,
          voice_fx_preset: els.wsVoiceFx ? els.wsVoiceFx.value : "none",
          change_note: "Workshop save",
        };
        // The voice source is sent only when the built-in source is the one selected.
        // Cloned and designed voices are set by their own actions and are never touched here.
        if (selectedSource === "builtin") {
          payload.voice_mode = "custom_voice";
          payload.voice_id = (ui.speaker && ui.speaker.value) || "default";
          payload.tts_instruct = els.wsTtsInstruct.value.trim();
        }
        if (pendingPortraitB64) payload.portrait_b64 = pendingPortraitB64;
        if (pendingPortraitSha) payload.primary_portrait_sha256 = pendingPortraitSha;
        if (pendingFullFrameSha) payload.full_frame_sha256 = pendingFullFrameSha;
        if (pendingPortraitCrop) payload.portrait_crop = pendingPortraitCrop;

        const updated = await patchCharacter(selectedChar.id, payload);
        // A recording that was imported but not yet used stays offered after the reload.
        const keepVoice = { sha: pendingVoiceRefSha, url: pendingVoiceUrl, transcript: pendingVoiceTranscript };
        const clipInfo = els.wsVoiceClipInfo ? els.wsVoiceClipInfo.textContent : "";
        const viewedSource = selectedSource;
        fieldsDirty = false;
        logEvent(`Saved ${updated.display_name} v${updated.active_version?.version_num}`);
        await refreshCatalog(updated.id);
        if (keepVoice.sha) {
          pendingVoiceRefSha = keepVoice.sha;
          pendingVoiceUrl = keepVoice.url;
          pendingVoiceTranscript = keepVoice.transcript;
          if (els.wsVoiceClipInfo) els.wsVoiceClipInfo.textContent = clipInfo;
        }
        if (viewedSource !== "builtin") selectedSource = viewedSource;
        renderVoice();
        setStatus(
          updated.voice_notice || `Saved as version ${updated.active_version?.version_num}.`,
          updated.voice_notice ? "warn" : "ok"
        );
      } catch (err) {
        setStatus(`Not saved: ${explain(err)}`, "error");
      } finally {
        els.wsSaveBtn.disabled = false;
      }
    });

    els.wsExportBtn.addEventListener("click", async () => {
      if (!selectedChar) return;
      try {
        const res = await exportCharacterBundle(selectedChar.id);
        setStatus(`Exported the saved version to ${res.exported_dir}.`, "ok");
        logEvent(`Exported ${selectedChar.display_name} bundle to ${res.exported_dir}`);
      } catch (err) {
        setStatus(`Export failed: ${explain(err)}`, "error");
      }
    });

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
  }

  return {
    bindEvents,
    refreshCatalog,
    reloadMemories: () => (selectedChar ? loadMemories(selectedChar.id) : Promise.resolve()),
  };
}
