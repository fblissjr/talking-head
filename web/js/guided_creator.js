import {
  answerGuidedCharacter,
  backGuidedCharacter,
  ingestMediaFile,
  startGuidedCharacter,
  synthesizeGuidedCharacter,
} from "./api.js";
import { openCropDialog } from "./crop_dialog.js";
import { formatVoiceIngestReceipt } from "./voice_receipt.js";

/**
 * Guided Character Creator modal controller.
 *
 * Flow:
 *   Step 0 (seed): Prompt, optional name, optional portrait/video & voice clip.
 *   Step 1 (question): Contextual vision-LLM questions with 3 numbered choices,
 *                      inline write-in, Back, and Skip & Build at any point.
 *   Step 2 (building): Synthesizes all Character Studio attributes and invokes
 *                      `onComplete` so Workshop saves/populates every field.
 */
export function createGuidedCreatorController({ getVoiceCatalog, logEvent, onComplete }) {
  const byId = (id) => document.getElementById(id);

  const el = {
    dialog: byId("ws-guided-dialog"),
    title: byId("ws-guided-title"),
    stepPill: byId("gd-step-pill"),
    closeBtn: byId("gd-close-btn"),
    skipTopBtn: byId("gd-skip-top-btn"),
    status: byId("gd-status"),

    stageSeed: byId("gd-stage-seed"),
    seedForm: byId("gd-seed-form"),
    idea: byId("gd-idea"),
    name: byId("gd-name"),
    framingSelect: byId("gd-framing-select"),
    mediaInput: byId("gd-media-input"),
    mediaClearBtn: byId("gd-media-clear-btn"),
    adjustBtn: byId("gd-adjust-framing-btn"),
    portraitWrap: byId("gd-portrait-wrap"),
    portraitPreview: byId("gd-portrait-preview"),
    ingestCandidates: byId("gd-ingest-candidates"),
    voiceInput: byId("gd-voice-input"),
    voiceClearBtn: byId("gd-voice-clear-btn"),
    voicePreview: byId("gd-voice-preview"),
    voiceAudio: byId("gd-voice-audio"),
    voiceTranscript: byId("gd-voice-transcript"),
    useVoiceClip: byId("gd-use-voice-clip"),
    startBtn: byId("gd-start-btn"),
    skipSeedBtn: byId("gd-skip-seed-btn"),
    cancelSeedBtn: byId("gd-cancel-seed-btn"),

    stageQuestion: byId("gd-stage-question"),
    lead: byId("gd-lead"),
    contextChips: byId("gd-context-chips"),
    questionText: byId("gd-question-text"),
    options: byId("gd-options"),
    customForm: byId("gd-custom-form"),
    customInput: byId("gd-custom-input"),
    customSubmit: byId("gd-custom-submit"),
    backBtn: byId("gd-back-btn"),
    skipBottomBtn: byId("gd-skip-bottom-btn"),

    stageBuilding: byId("gd-stage-building"),
    buildingMsg: byId("gd-building-msg"),
  };

  let state = {
    mode: "create", // "create" | "rebuild"
    targetCharacterId: null,
    stage: "seed", // "seed" | "question" | "building"
    busy: false,
    sessionId: null,
    step: 0,
    maxQuestions: 4,
    question: null,
    answers: [],
    lastLookFile: null,
    handCropFile: null,
    portraitB64: null,
    portraitSha: null,
    portraitUrl: null,
    fullFrameSha: null,
    portraitCrop: null,
    voiceRefSha: null,
    voiceUrl: null,
    voiceTranscript: "",
    voiceReceipt: "",
  };

  function explain(err) {
    const raw = String((err && err.message) || err || "Unknown error");
    const m = raw.match(/^HTTP (\d+): ([\s\S]*)$/);
    if (!m) return raw;
    try {
      const parsed = JSON.parse(m[2]);
      if (parsed && typeof parsed.detail === "string") return parsed.detail;
    } catch {
      const partial = m[2].match(/"detail"\s*:\s*"((?:[^"\\]|\\.)*)/);
      if (partial) return partial[1].replace(/\\"/g, '"');
    }
    return m[2] || `The server answered with status ${m[1]}.`;
  }

  function setStatus(msg = "", kind = "") {
    if (!el.status) return;
    el.status.textContent = msg;
    el.status.className = "gd-status ws-status" + (kind ? ` is-${kind}` : "");
  }

  function setBusy(busy) {
    state.busy = !!busy;
    const disableList = [
      el.startBtn,
      el.skipSeedBtn,
      el.skipTopBtn,
      el.skipBottomBtn,
      el.backBtn,
      el.customSubmit,
      el.mediaClearBtn,
      el.voiceClearBtn,
    ];
    disableList.forEach((btn) => {
      if (btn) btn.disabled = state.busy;
    });
    if (el.options) {
      el.options.querySelectorAll("button").forEach((btn) => {
        btn.disabled = state.busy;
      });
    }
    if (el.customInput) el.customInput.disabled = state.busy;
  }

  function setStage(stage) {
    state.stage = stage;
    const isSeed = stage === "seed";
    const isQuestion = stage === "question";
    const isBuilding = stage === "building";

    if (el.stageSeed) {
      el.stageSeed.classList.toggle("hidden", !isSeed);
      el.stageSeed.hidden = !isSeed;
    }
    if (el.stageQuestion) {
      el.stageQuestion.classList.toggle("hidden", !isQuestion);
      el.stageQuestion.hidden = !isQuestion;
    }
    if (el.stageBuilding) {
      el.stageBuilding.classList.toggle("hidden", !isBuilding);
      el.stageBuilding.hidden = !isBuilding;
    }
    if (el.skipTopBtn) {
      el.skipTopBtn.classList.toggle("hidden", !isQuestion);
    }
    if (el.stepPill) {
      if (isSeed) el.stepPill.textContent = "Start";
      else if (isQuestion) el.stepPill.textContent = `Question ${state.step} of ${state.maxQuestions}`;
      else el.stepPill.textContent = "Building";
    }
  }

  function clearPortraitState() {
    state.lastLookFile = null;
    state.handCropFile = null;
    state.portraitB64 = null;
    state.portraitSha = null;
    state.portraitUrl = null;
    state.fullFrameSha = null;
    state.portraitCrop = null;
    if (el.portraitWrap) el.portraitWrap.classList.add("hidden");
    if (el.portraitPreview) el.portraitPreview.removeAttribute("src");
    if (el.ingestCandidates) {
      el.ingestCandidates.innerHTML = "";
      el.ingestCandidates.classList.add("hidden");
    }
    if (el.adjustBtn) el.adjustBtn.classList.add("hidden");
    if (el.mediaClearBtn) el.mediaClearBtn.classList.add("hidden");
  }

  function clearVoiceState() {
    state.voiceRefSha = null;
    state.voiceUrl = null;
    state.voiceTranscript = "";
    state.voiceReceipt = "";
    if (el.voicePreview) el.voicePreview.classList.add("hidden");
    if (el.voiceAudio) {
      el.voiceAudio.pause();
      el.voiceAudio.removeAttribute("src");
    }
    if (el.voiceTranscript) el.voiceTranscript.textContent = "";
    if (el.useVoiceClip) el.useVoiceClip.checked = false;
    if (el.voiceClearBtn) el.voiceClearBtn.classList.add("hidden");
  }

  // What a hand-framed portrait is cut from, best first: the photo just uploaded, the stored
  // uncut picture, or the portrait itself.
  function framingSource() {
    if (state.handCropFile) return { source: state.handCropFile, suggestion: state.portraitCrop };
    if (state.fullFrameSha) return { source: `/api/blobs/${state.fullFrameSha}`, suggestion: state.portraitCrop };
    const src = state.portraitUrl || state.portraitB64;
    return src ? { source: src } : null;
  }

  async function adjustFraming() {
    const from = framingSource();
    if (!from) return;
    const opened = state;
    try {
      const framed = await openCropDialog(from);
      if (!framed || state !== opened) return;
      state.portraitB64 = framed.dataUrl;
      state.portraitSha = null;
      state.portraitUrl = null;
      state.portraitCrop = framed.meta;
      renderPortraitPreview();
      setStatus("Framing set.", "ok");
    } catch (err) {
      setStatus(explain(err), "error");
    }
  }

  function renderPortraitPreview() {
    const src = state.portraitUrl || state.portraitB64;
    el.adjustBtn?.classList.toggle("hidden", !src);
    if (!el.portraitWrap || !el.portraitPreview) return;
    if (src) {
      el.portraitPreview.src = src;
      el.portraitWrap.classList.remove("hidden");
      if (el.mediaClearBtn) el.mediaClearBtn.classList.remove("hidden");
    } else {
      el.portraitWrap.classList.add("hidden");
      el.portraitPreview.removeAttribute("src");
      if (el.mediaClearBtn) el.mediaClearBtn.classList.add("hidden");
    }
  }

  function renderVoicePreview() {
    if (!el.voicePreview || !el.voiceAudio) return;
    if (state.voiceRefSha && state.voiceUrl) {
      if (el.voiceAudio.getAttribute("src") !== state.voiceUrl) {
        el.voiceAudio.src = state.voiceUrl;
      }
      if (el.voiceTranscript) {
        const receiptLine = state.voiceReceipt ? `${state.voiceReceipt} — ` : "";
        el.voiceTranscript.textContent = state.voiceTranscript
          ? `${receiptLine}Transcript: "${state.voiceTranscript}"`
          : state.voiceReceipt
            ? `${state.voiceReceipt} (no transcript text detected).`
            : "Clear speech clip ready (no transcript text detected).";
      }
      el.voicePreview.classList.remove("hidden");
      if (el.voiceClearBtn) el.voiceClearBtn.classList.remove("hidden");
    } else {
      el.voicePreview.classList.add("hidden");
      el.voiceAudio.pause();
      el.voiceAudio.removeAttribute("src");
      if (el.voiceClearBtn) el.voiceClearBtn.classList.add("hidden");
    }
  }

  function renderContextChips() {
    if (!el.contextChips) return;
    el.contextChips.innerHTML = "";
    const thumbSrc = state.portraitUrl || state.portraitB64;
    if (thumbSrc) {
      const chip = document.createElement("span");
      chip.className = "gd-chip";
      const img = document.createElement("img");
      img.src = thumbSrc;
      img.alt = "Portrait attached";
      const txt = document.createElement("span");
      txt.textContent = "Portrait vision active";
      chip.append(img, txt);
      el.contextChips.appendChild(chip);
    }
    if (state.voiceRefSha) {
      const chip = document.createElement("span");
      chip.className = "gd-chip";
      chip.textContent =
        el.useVoiceClip && el.useVoiceClip.checked ? "Voice clip (cloning)" : "Voice sample attached";
      el.contextChips.appendChild(chip);
    }
    (state.answers || []).forEach((item, idx) => {
      const ans = String(item.answer || "").trim();
      if (!ans) return;
      const chip = document.createElement("span");
      chip.className = "gd-chip gd-chip-answer";
      chip.textContent = `Q${idx + 1}: ${ans.length > 36 ? ans.slice(0, 35) + "…" : ans}`;
      chip.title = ans;
      el.contextChips.appendChild(chip);
    });
  }

  function renderQuestionStage(q, { previousAnswer = "" } = {}) {
    state.question = q;
    setStage("question");
    if (el.lead) el.lead.textContent = q.lead || "";
    if (el.questionText) el.questionText.textContent = q.prompt || "";
    renderContextChips();

    if (el.options) {
      el.options.innerHTML = "";
      (q.options || []).forEach((opt, i) => {
        const idx = opt.index || i + 1;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "gd-option-btn";

        const badge = document.createElement("span");
        badge.className = "gd-option-num";
        badge.textContent = String(idx);

        const body = document.createElement("span");
        body.className = "gd-option-body";
        const strong = document.createElement("strong");
        strong.textContent = opt.label || `Option ${idx}`;
        const detail = document.createElement("span");
        detail.className = "gd-option-detail";
        detail.textContent = opt.detail ? `: ${opt.detail}` : "";
        body.append(strong, detail);

        btn.append(badge, body);
        btn.addEventListener("click", () => {
          const text = opt.detail ? `${opt.label}: ${opt.detail}` : opt.label;
          submitAnswer(text, idx);
        });
        el.options.appendChild(btn);
      });
    }
    if (el.customInput) {
      el.customInput.value = previousAnswer || "";
    }
    if (el.questionText) {
      el.questionText.focus({ preventScroll: true });
    }
  }

  async function runIngest(file, { forVoice, recrop = false }) {
    const framing = el.framingSelect ? el.framingSelect.value : "head_shoulders";
    const isImage = (file.type || "").startsWith("image/");
    setStatus(`Reading ${file.name}...`, "busy");
    try {
      const res = await ingestMediaFile(file, { framing, transcribe: !recrop && !isImage });
      const portraits = Array.isArray(res.portraits) ? res.portraits : [];

      if (!forVoice) {
        if (el.ingestCandidates) el.ingestCandidates.innerHTML = "";
        const selectCandidate = (cand, btnEl) => {
          const whole = isImage && cand.face_detected === false && !!cand.full_frame_sha256;
          state.portraitB64 = null;
          state.portraitSha = whole ? cand.full_frame_sha256 : cand.portrait_sha256;
          state.portraitUrl = whole ? cand.full_frame_url : cand.portrait_url;
          state.fullFrameSha = cand.full_frame_sha256;
          state.portraitCrop = whole ? null : cand.crop_meta || null;
          // The stored full frame of a photo is downscaled, so cut from the photo itself.
          state.handCropFile = isImage ? file : null;
          renderPortraitPreview();
          if (el.ingestCandidates) {
            el.ingestCandidates.querySelectorAll(".ingest-thumb").forEach((node) => node.classList.remove("active"));
          }
          if (btnEl) btnEl.classList.add("active");
        };
        if (portraits.length > 0) selectCandidate(portraits[0], null);
        const showStrip = portraits.length > 1 && el.ingestCandidates;
        if (el.ingestCandidates) {
          el.ingestCandidates.classList.toggle("hidden", !showStrip);
          if (showStrip) {
            portraits.forEach((cand, idx) => {
              const btn = document.createElement("button");
              btn.type = "button";
              btn.className = "ingest-thumb" + (idx === 0 ? " active" : "");
              btn.title = cand.face_detected === false ? "No face detected" : `Frame at ${cand.timestamp_s}s`;
              const img = document.createElement("img");
              img.src = cand.portrait_url;
              img.alt = `Portrait candidate ${idx + 1}`;
              btn.appendChild(img);
              btn.addEventListener("click", () => selectCandidate(cand, btn));
              el.ingestCandidates.appendChild(btn);
            });
          }
        }
      }

      if (res.voice_clip && !recrop) {
        const vc = typeof getVoiceCatalog === "function" ? getVoiceCatalog() : null;
        const cloneOk = !vc || !vc.clone || vc.clone.available !== false;
        state.voiceRefSha = res.voice_clip.voice_ref_sha256;
        state.voiceUrl = res.voice_clip.voice_url || `/api/blobs/${res.voice_clip.voice_ref_sha256}`;
        state.voiceTranscript = res.voice_clip.transcript || "";
        state.voiceReceipt = formatVoiceIngestReceipt(res.voice_clip, file.name);
        if (el.useVoiceClip) {
          el.useVoiceClip.checked = !!cloneOk;
          el.useVoiceClip.disabled = !cloneOk;
        }
        renderVoicePreview();
      } else if (forVoice && !res.voice_clip) {
        setStatus(`No clear speech was found in ${file.name}. Try a clip with one person talking.`, "warn");
        return;
      }

      if (forVoice) {
        setStatus(
          state.voiceReceipt ? `Voice clip ready (${state.voiceReceipt}).` : "Voice clip ready.",
          "ok"
        );
      } else if (portraits.length > 0) {
        setStatus(
          res.voice_clip && !recrop
            ? "Portrait and speech clip ready for guided creation."
            : res.no_speech && !recrop
              ? "Portrait ready for guided creation. The file has no clear speech, so its voice cannot be cloned."
              : "Portrait ready for guided creation.",
          "ok"
        );
      } else {
        setStatus(
          res.no_speech
            ? `No picture and no clear speech were found in ${file.name}.`
            : "No portrait frames were found in that file.",
          "warn"
        );
      }
    } catch (err) {
      if (!forVoice && isImage) {
        const dataUrl = await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(typeof reader.result === "string" ? reader.result : null);
          reader.onerror = () => reject(new Error("Could not read selected image"));
          reader.readAsDataURL(file);
        }).catch(() => null);
        if (dataUrl) {
          state.portraitB64 = dataUrl;
          state.portraitSha = null;
          state.portraitUrl = null;
          state.fullFrameSha = null;
          state.portraitCrop = null;
          state.handCropFile = file;
          renderPortraitPreview();
          setStatus("Image loaded directly (crop unavailable).", "warn");
          return;
        }
      }
      setStatus(`Could not read ${file.name}: ${explain(err)}`, "error");
    }
  }

  function seedPayload() {
    return {
      idea: (el.idea?.value || "").trim(),
      name_hint: (el.name?.value || "").trim(),
      portrait_b64: !state.portraitSha && state.portraitB64 ? state.portraitB64 : undefined,
      portrait_sha256: state.portraitSha || undefined,
      full_frame_sha256: state.fullFrameSha || undefined,
      portrait_crop: state.portraitCrop || undefined,
      voice_ref_sha256: state.voiceRefSha || undefined,
      voice_transcript: state.voiceTranscript || "",
      use_voice_clip: !!(el.useVoiceClip && el.useVoiceClip.checked && state.voiceRefSha),
      target_character_id: state.targetCharacterId || undefined,
    };
  }

  async function startSession() {
    if (state.busy) return;
    const payload = seedPayload();
    if (!payload.idea && !payload.name_hint && !payload.portrait_b64 && !payload.portrait_sha256 && !payload.voice_ref_sha256) {
      setStatus("Enter a short idea, a name, a portrait, or a voice clip to begin.", "warn");
      el.idea?.focus();
      return;
    }
    setBusy(true);
    setStatus("Thinking of the best first question...", "busy");
    try {
      const res = await startGuidedCharacter({ ...payload, max_questions: state.maxQuestions });
      state.sessionId = res.session_id;
      state.step = res.step || 1;
      state.maxQuestions = res.max_questions || state.maxQuestions;
      state.answers = Array.isArray(res.answers) ? res.answers : [];
      if (res.portrait_sha256 && !state.portraitSha) {
        state.portraitSha = res.portrait_sha256;
        state.portraitUrl = `/api/blobs/${res.portrait_sha256}`;
        state.portraitB64 = null;
      }
      setStatus("");
      renderQuestionStage(res.question);
      logEvent?.(`Started guided creator (${res.session_id}, vision=${res.used_portrait ? "on" : "off"})`);
    } catch (err) {
      setStatus(`Could not start guided questions: ${explain(err)}`, "error");
    } finally {
      setBusy(false);
    }
  }

  async function submitAnswer(answerText, optionIndex = null) {
    if (state.busy || !state.sessionId) return;
    const clean = String(answerText || "").trim();
    if (!clean) {
      el.customInput?.focus();
      return;
    }
    setBusy(true);
    setStatus("Thinking of the next question...", "busy");
    try {
      const res = await answerGuidedCharacter(state.sessionId, {
        answer: clean,
        option_index: optionIndex,
      });
      state.answers = Array.isArray(res.answers) ? res.answers : state.answers;
      if (res.done || !res.question) {
        setBusy(false);
        await runSynthesize({ skippedEarly: false });
        return;
      }
      state.step = res.step || state.step + 1;
      setStatus("");
      renderQuestionStage(res.question);
    } catch (err) {
      setStatus(`Could not record answer: ${explain(err)}`, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleBack() {
    if (state.busy) return;
    if (!state.sessionId) {
      setStage("seed");
      return;
    }
    setBusy(true);
    setStatus("");
    try {
      const res = await backGuidedCharacter(state.sessionId);
      if (res.at_seed) {
        state.sessionId = null;
        state.step = 0;
        state.question = null;
        state.answers = [];
        setStage("seed");
        el.idea?.focus();
      } else if (res.question) {
        state.step = res.step || 1;
        state.answers = Array.isArray(res.answers) ? res.answers : [];
        renderQuestionStage(res.question, { previousAnswer: res.previous_answer || "" });
      }
    } catch (err) {
      setStatus(`Could not go back: ${explain(err)}`, "error");
    } finally {
      setBusy(false);
    }
  }

  async function runSynthesize({ skippedEarly = true } = {}) {
    if (state.busy) return;
    const payload = state.sessionId
      ? { session_id: state.sessionId, skipped_early: !!skippedEarly }
      : { ...seedPayload(), skipped_early: true };
    if (
      !state.sessionId &&
      !payload.idea &&
      !payload.name_hint &&
      !payload.portrait_b64 &&
      !payload.portrait_sha256 &&
      !payload.voice_ref_sha256
    ) {
      setStatus("Give me at least a short idea, a name, a portrait, or a voice clip first.", "warn");
      el.idea?.focus();
      return;
    }
    const prevStage = state.stage;
    setBusy(true);
    setStatus("");
    setStage("building");
    if (el.buildingMsg) {
      el.buildingMsg.textContent = "Synthesizing your complete Character Studio profile...";
    }
    try {
      const res = await synthesizeGuidedCharacter(payload);
      await onComplete?.({
        mode: state.mode,
        targetCharacterId: state.targetCharacterId,
        sessionId: res.session_id,
        draft: res.draft || {},
        media: res.media || {},
        skippedEarly: !!res.skipped_early,
        setProgress: (msg) => {
          if (el.buildingMsg) el.buildingMsg.textContent = msg;
        },
      });
      closeDialog({ force: true });
    } catch (err) {
      setStage(prevStage);
      setStatus(`Could not finish building character: ${explain(err)}`, "error");
    } finally {
      setBusy(false);
    }
  }

  function closeDialog({ force = false } = {}) {
    if (!el.dialog || !el.dialog.open) return;
    if (!force && state.busy) return;
    if (!force && state.stage === "question" && state.answers.length > 0) {
      if (!window.confirm("Leave the guided creator? Your answers so far will be discarded.")) {
        return;
      }
    }
    el.dialog.close(force ? "completed" : "cancelled");
  }

  function open({ mode = "create", seed = null } = {}) {
    if (!el.dialog) return;
    state = {
      mode: mode === "rebuild" ? "rebuild" : "create",
      targetCharacterId: (seed && seed.targetCharacterId) || null,
      stage: "seed",
      busy: false,
      sessionId: null,
      step: 0,
      maxQuestions: 4,
      question: null,
      answers: [],
      lastLookFile: null,
      handCropFile: null,
      portraitB64: (seed && seed.portraitB64) || null,
      portraitSha: (seed && seed.portraitSha) || null,
      portraitUrl: (seed && seed.portraitUrl) || null,
      fullFrameSha: (seed && seed.fullFrameSha) || null,
      portraitCrop: (seed && seed.portraitCrop) || null,
      voiceRefSha: (seed && seed.voiceRefSha) || null,
      voiceUrl: (seed && seed.voiceUrl) || null,
      voiceTranscript: (seed && seed.voiceTranscript) || "",
      voiceReceipt: (seed && seed.voiceReceipt) || "",
    };

    if (el.title) {
      el.title.textContent =
        state.mode === "rebuild" ? "Guided Character Rebuild" : "Guided Character Creator";
    }
    if (el.idea) el.idea.value = (seed && seed.idea) || "";
    if (el.name) el.name.value = (seed && seed.nameHint) || "";
    if (el.useVoiceClip) {
      const vc = typeof getVoiceCatalog === "function" ? getVoiceCatalog() : null;
      const cloneOk = !vc || !vc.clone || vc.clone.available !== false;
      el.useVoiceClip.disabled = !cloneOk;
      el.useVoiceClip.checked = !!(seed && seed.useVoiceClip && cloneOk);
    }
    if (el.ingestCandidates) {
      el.ingestCandidates.innerHTML = "";
      el.ingestCandidates.classList.add("hidden");
    }
    renderPortraitPreview();
    renderVoicePreview();
    setStatus("");
    setBusy(false);
    setStage("seed");
    el.dialog.returnValue = "";
    el.dialog.showModal();
    el.idea?.focus();
  }

  function bindEvents() {
    if (!el.dialog) return;

    el.dialog.addEventListener("cancel", (ev) => {
      if (state.busy || (state.stage === "question" && state.answers.length > 0)) {
        ev.preventDefault();
        closeDialog();
      }
    });
    el.dialog.addEventListener("close", () => {
      el.dialog.returnValue = "";
      if (el.voiceAudio) el.voiceAudio.pause();
    });

    el.closeBtn?.addEventListener("click", () => closeDialog());
    el.cancelSeedBtn?.addEventListener("click", () => closeDialog());

    el.seedForm?.addEventListener("submit", (ev) => {
      ev.preventDefault();
      startSession();
    });
    el.skipSeedBtn?.addEventListener("click", () => runSynthesize({ skippedEarly: true }));
    el.skipTopBtn?.addEventListener("click", () => runSynthesize({ skippedEarly: true }));
    el.skipBottomBtn?.addEventListener("click", () => runSynthesize({ skippedEarly: true }));
    el.backBtn?.addEventListener("click", handleBack);

    el.customForm?.addEventListener("submit", (ev) => {
      ev.preventDefault();
      submitAnswer(el.customInput?.value || "", null);
    });
    el.customInput?.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.isComposing) {
        ev.preventDefault();
        submitAnswer(el.customInput.value, null);
      }
    });

    el.dialog.addEventListener("keydown", (ev) => {
      if (state.stage !== "question" || state.busy) return;
      const tag = (document.activeElement && document.activeElement.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (ev.key === "1" || ev.key === "2" || ev.key === "3") {
        const idx = Number(ev.key);
        const opt = (state.question?.options || [])[idx - 1];
        if (opt) {
          ev.preventDefault();
          submitAnswer(opt.detail ? `${opt.label}: ${opt.detail}` : opt.label, idx);
        }
      }
    });

    el.mediaInput?.addEventListener("change", async () => {
      const file = el.mediaInput.files?.[0];
      el.mediaInput.value = "";
      if (!file) return;
      state.lastLookFile = file;
      await runIngest(file, { forVoice: false });
    });
    el.framingSelect?.addEventListener("change", () => {
      if (state.lastLookFile) runIngest(state.lastLookFile, { forVoice: false, recrop: true });
    });
    el.adjustBtn?.addEventListener("click", adjustFraming);

    el.mediaClearBtn?.addEventListener("click", () => {
      clearPortraitState();
      setStatus("");
    });

    el.voiceInput?.addEventListener("change", async () => {
      const file = el.voiceInput.files?.[0];
      el.voiceInput.value = "";
      if (!file) return;
      await runIngest(file, { forVoice: true });
    });
    el.voiceClearBtn?.addEventListener("click", () => {
      clearVoiceState();
      setStatus("");
    });
  }

  return {
    bindEvents,
    open,
  };
}
