import {
  deleteSavedSession,
  deleteSavedSessions,
  fetchModelsCatalog,
  fetchSystemPresets,
  fetchTelemetryTurns,
  reloadSystemPresets,
  triggerTune,
} from "./api.js";
import { confirmAction } from "./confirm_dialog.js";

export function createXrayController({
  els,
  sendJson,
  onToggleWebcam,
  onSetVisionMode,
  getProfileId,
  onConversationsChanged,
}) {
  let llmModelsCatalog = [];
  let ttsModelsCatalog = [];
  let currentConfig = {};
  let forceNextConfigSync = false;
  let visionMaxEdge = 512;
  let visionGeometry = {
    patchAlignPx: 32,
    minPixels: 65536,
    ambientMaxTokens: 128,
    detailMaxTokens: 260,
    supportsSystemMedia: false,
    supportsVideo: false,
    classifierPollMs: 400,
    classifierMaxEdge: 384,
    classifierBackend: "pixel_diff",
  };
  const traceBuffer = [];

  function logEvent(msg) {
    const ts = new Date().toISOString().slice(11, 23);
    const formatted = `[${ts}] ${msg}`;
    traceBuffer.push(formatted);
    if (traceBuffer.length > 500) traceBuffer.shift();
    const line = document.createElement("div");
    line.textContent = formatted;
    els.eventLog.prepend(line);
    while (els.eventLog.children.length > 80) {
      els.eventLog.removeChild(els.eventLog.lastChild);
    }
  }

  function setBar(barEl, valEl, ms, scaleMax = 1500) {
    if (ms == null) {
      barEl.style.width = "0%";
      valEl.textContent = "--";
      return;
    }
    const pct = Math.min(100, Math.max(3, (ms / scaleMax) * 100));
    barEl.style.width = `${pct.toFixed(1)}%`;
    valEl.textContent = `${Math.round(ms)} ms`;
  }

  function updateVisionTier(tier) {
    if (!els.chipVisionTier) return;
    els.chipVisionTier.textContent = tier && tier !== "none" ? tier : "--";
  }

  function formatSamplingReceipt(perf) {
    if (!perf || typeof perf !== "object" || Array.isArray(perf)) {
      return { text: "--", title: "" };
    }
    const sampling = perf.sampling;
    if (!sampling || typeof sampling !== "object" || Array.isArray(sampling)) {
      return { text: "--", title: "" };
    }
    const values = sampling.values;
    if (!values || typeof values !== "object" || Array.isArray(values)) {
      return { text: "--", title: "" };
    }
    const entries = Object.entries(values);
    if (entries.length === 0) {
      return { text: "--", title: "" };
    }
    const sources =
      sampling.sources && typeof sampling.sources === "object" && !Array.isArray(sampling.sources)
        ? sampling.sources
        : {};
    const formatDroppedItem = (d) => {
      if (d && typeof d === "object" && !Array.isArray(d)) {
        const label = d.key || d.field || d.name || d.param || "";
        const source = typeof d.source === "string" ? d.source.trim() : "";
        const reason = typeof d.reason === "string" ? d.reason.trim() : "";
        const detail = [source, reason].filter(Boolean).join(": ");
        if (label && detail) return `${label} (${detail})`;
        if (label || detail) return String(label || detail);
        return JSON.stringify(d);
      }
      return String(d);
    };
    let droppedCount = 0;
    let droppedDesc = "";
    const dropped = sampling.dropped;
    if (Array.isArray(dropped) && dropped.length > 0) {
      droppedCount = dropped.length;
      droppedDesc = dropped.map(formatDroppedItem).join(", ");
    } else if (dropped && typeof dropped === "object" && !Array.isArray(dropped)) {
      const dk = Object.keys(dropped);
      if (dk.length > 0) {
        droppedCount = dk.length;
        droppedDesc = dk.map((k) => `${k}=${dropped[k]}`).join(", ");
      }
    }

    const primaryOrder = [
      ["temperature", "t"],
      ["top_p", "p"],
      ["top_k", "k"],
      ["min_p", "min_p"],
      ["presence_penalty", "pp"],
    ];
    const shortParts = [];
    for (const [key, alias] of primaryOrder) {
      if (Object.prototype.hasOwnProperty.call(values, key) && values[key] != null) {
        shortParts.push(`${alias}=${values[key]}`);
      }
    }
    if (shortParts.length === 0) {
      for (const [key, val] of entries.slice(0, 3)) {
        shortParts.push(`${key}=${val}`);
      }
    }
    const dropTag = droppedCount > 0 ? ` · !${droppedCount} dropped` : "";
    const text = `${shortParts.join(" ")}${dropTag}`;

    const titleParts = entries.map(([key, val]) => {
      const src = typeof sources[key] === "string" && sources[key].trim() ? sources[key].trim() : "";
      return `${key}=${val}${src ? ` (${src})` : ""}`;
    });
    if (droppedCount > 0) {
      titleParts.push(`dropped: ${droppedDesc}`);
    }
    return { text, title: titleParts.join(" · ") };
  }

  function updateMetrics(m) {
    if (!m) return;
    const scale = Math.max(1200, m.e2e_first_frame_ms || 0, m.llm_total_ms || 0);
    setBar(els.barStt, els.valStt, m.stt_ms, scale);
    setBar(els.barTtft, els.valTtft, m.llm_ttft_ms, scale);
    setBar(els.barTts, els.valTts, m.tts_first_audio_ms, scale);
    if (els.valTts) {
      els.valTts.title = m.tts_voice_cache ? `TTS voice cache: ${m.tts_voice_cache}` : "";
    }
    setBar(els.barE2e, els.valE2e, m.e2e_first_frame_ms, scale);
    els.chipTps.textContent = m.llm_tok_per_sec != null ? `${m.llm_tok_per_sec}` : "--";
    const ttsCacheTag = m.tts_voice_cache ? ` · tts:${m.tts_voice_cache}` : "";
    if (m.llm_cache_outcome) {
      const tok = m.llm_cache_read_tokens != null ? ` (${m.llm_cache_read_tokens} tok)` : "";
      const cause = m.llm_cache_cause ? ` · ${m.llm_cache_cause}` : "";
      const vhit =
        m.vision_cached != null && m.vision_total != null && m.vision_total > 0
          ? ` · v-hit ${m.vision_cached}/${m.vision_total}`
          : "";
      els.chipCache.textContent = `${m.llm_cache_outcome}${tok}${cause}${vhit}${ttsCacheTag}`;
    } else if (m.llm_cache_read_tokens != null) {
      els.chipCache.textContent = `${m.llm_cache_read_tokens} tok${ttsCacheTag}`;
    } else if (m.tts_voice_cache) {
      els.chipCache.textContent = `tts:${m.tts_voice_cache}`;
    } else {
      els.chipCache.textContent = "--";
    }
    if (els.chipSamplers) {
      const receipt = formatSamplingReceipt(m.heylook_perf);
      els.chipSamplers.textContent = receipt.text;
      els.chipSamplers.title = receipt.title;
    }
    updateVisionTier(m.vision_media_tier);
    els.chipRenderMs.textContent = m.renderer_avg_frame_ms != null ? `${m.renderer_avg_frame_ms} ms` : "--";
    els.chipVram.textContent = m.renderer_vram_mb != null ? `${Math.round(m.renderer_vram_mb)} MiB` : "CPU/mock";
  }

  function updateCallerAcoustics(msg) {
    if (!els.chipCallerVoice || !msg) return;
    const cues = Array.isArray(msg.voice_cues) ? msg.voice_cues : [];
    const ac = msg.acoustics && typeof msg.acoustics === "object" ? msg.acoustics : null;
    const deltas = msg.voice_deltas && typeof msg.voice_deltas === "object" ? msg.voice_deltas : null;
    const probes = msg.audio_probes && typeof msg.audio_probes === "object" ? msg.audio_probes : null;
    const probeMargins =
      probes && probes.margins && typeof probes.margins === "object" ? probes.margins : null;
    const hasProbes = !!(probeMargins && Object.keys(probeMargins).length > 0);
    const probeSkipped = probes && typeof probes.skipped_reason === "string" ? probes.skipped_reason : "";
    if (!ac && cues.length === 0 && !hasProbes && !probeSkipped) {
      if (msg.backend === "text_input") {
        els.chipCallerVoice.textContent = "--";
        els.chipCallerVoice.title = "";
      }
      return;
    }
    if (cues.length > 0) {
      els.chipCallerVoice.textContent = cues.join(", ");
    } else if (ac) {
      const f0 = ac.f0_median_hz != null ? `${Math.round(ac.f0_median_hz)}Hz` : "";
      const wps = ac.words_per_sec != null ? `${Number(ac.words_per_sec).toFixed(1)}wps` : "";
      const bits = [f0, wps].filter(Boolean).join(" · ");
      els.chipCallerVoice.textContent = bits ? `neutral (${bits})` : "neutral";
    } else if (hasProbes) {
      els.chipCallerVoice.textContent = "neutral (probes)";
    } else if (probeSkipped) {
      els.chipCallerVoice.textContent = `neutral (${probeSkipped})`;
    }
    const parts = [];
    if (ac) {
      if (ac.voiced_ratio != null) parts.push(`voiced=${Math.round(ac.voiced_ratio * 100)}%`);
      if (ac.hf_lf_db != null) parts.push(`hf/lf=${Number(ac.hf_lf_db).toFixed(1)}dB`);
      if (ac.rms_db != null) parts.push(`rms=${Number(ac.rms_db).toFixed(1)}dB`);
      if (ac.f0_median_hz != null) parts.push(`f0=${Math.round(ac.f0_median_hz)}Hz`);
      if (ac.f0_iqr_st != null) parts.push(`iqr=${Number(ac.f0_iqr_st).toFixed(1)}st`);
      if (ac.pause_ratio != null) parts.push(`pause=${Math.round(ac.pause_ratio * 100)}%`);
      if (ac.words_per_sec != null) parts.push(`wps=${Number(ac.words_per_sec).toFixed(1)}`);
      if (deltas && deltas.f0_delta_st != null) {
        const s = deltas.f0_delta_st >= 0 ? "+" : "";
        parts.push(`Δf0=${s}${Number(deltas.f0_delta_st).toFixed(1)}st`);
      }
    }
    if (hasProbes) {
      const firedSet = new Set(Array.isArray(probes.fired) ? probes.fired : []);
      const ranked = Object.entries(probeMargins)
        .filter(([, v]) => Number.isFinite(Number(v)))
        .sort((a, b) => Number(b[1]) - Number(a[1]))
        .map(([k, v]) => {
          const num = Number(v);
          const sign = num >= 0 ? "+" : "";
          return `${k}=${sign}${num.toFixed(3)}${firedSet.has(k) ? "*" : ""}`;
        });
      if (ranked.length > 0) {
        const meta = [probes.backend, probes.embed_ms != null ? `${Math.round(probes.embed_ms)}ms` : ""]
          .filter(Boolean)
          .join(" ");
        parts.push(`probes${meta ? `(${meta})` : ""}: ${ranked.join(", ")}`);
      }
    } else if (probeSkipped) {
      parts.push(`probes: skipped (${probeSkipped})`);
    }
    els.chipCallerVoice.title = parts.join(" · ");
  }

  function updateVisionGeometry(msg) {
    if (!msg) return;
    if (msg.vision_patch_align_px != null) {
      visionGeometry.patchAlignPx = Number(msg.vision_patch_align_px) || 32;
    }
    if (msg.vision_min_pixels != null) {
      visionGeometry.minPixels = Number(msg.vision_min_pixels) || 65536;
    }
    if (msg.vision_ambient_max_tokens != null) {
      visionGeometry.ambientMaxTokens = Number(msg.vision_ambient_max_tokens) || 128;
    }
    if (msg.vision_detail_max_tokens != null) {
      visionGeometry.detailMaxTokens = Number(msg.vision_detail_max_tokens) || 260;
    }
    if (msg.supports_system_media != null) {
      visionGeometry.supportsSystemMedia = !!msg.supports_system_media;
    }
    if (msg.supports_video != null) {
      visionGeometry.supportsVideo = !!msg.supports_video;
    }
    if (msg.classifier_poll_ms != null) {
      visionGeometry.classifierPollMs = Number(msg.classifier_poll_ms) || 400;
    }
    if (msg.classifier_max_edge != null) {
      visionGeometry.classifierMaxEdge = Number(msg.classifier_max_edge) || 384;
    }
    if (msg.classifier_backend != null) {
      visionGeometry.classifierBackend = String(msg.classifier_backend || "pixel_diff");
    }
    if (els.vdGeom) {
      const sysLabel = visionGeometry.supportsSystemMedia ? "sys-media: on" : "sys-media: off";
      const vidLabel = visionGeometry.supportsVideo ? "video: on" : "video: off";
      els.vdGeom.textContent = `${visionGeometry.patchAlignPx}px grid · ${sysLabel} · ${vidLabel} · ${visionGeometry.classifierBackend}`;
    }
  }

  function renderVisionDecisions(msg) {
    if (!els.vdBars || !els.vdBackend) return;
    if (!msg || !msg.ready) {
      els.vdBackend.textContent = (msg && msg.backend) || "idle";
      els.vdBars.innerHTML = "";
      return;
    }
    const msPart = msg.embed_ms != null ? ` · ${msg.embed_ms} ms` : "";
    const deltaPart = msg.scene_delta != null ? ` · Δ ${Number(msg.scene_delta).toFixed(2)}` : "";
    const retryPart = msg.retry_in_s != null ? ` (retry ${msg.retry_in_s}s)` : "";
    els.vdBackend.textContent = `${msg.backend || "tier1"}${msPart}${deltaPart}${retryPart}`;
    if (els.vdGeom) {
      if (msg.disabled_reason) {
        els.vdGeom.textContent = `fallback: ${String(msg.disabled_reason).slice(0, 96)}`;
        els.vdGeom.title = String(msg.disabled_reason);
      } else {
        const sysLabel = visionGeometry.supportsSystemMedia ? "sys-media: on" : "sys-media: off";
        const vidLabel = visionGeometry.supportsVideo ? "video: on" : "video: off";
        els.vdGeom.textContent = `${visionGeometry.patchAlignPx}px grid · ${sysLabel} · ${vidLabel} · ${visionGeometry.classifierBackend}`;
        els.vdGeom.title = "";
      }
    }

    const rows = [];
    const choices = msg.choices || {};
    Object.entries(choices).forEach(([name, info]) => {
      if (!info || !info.top) return;
      rows.push({
        label: `${name}: ${info.top}`,
        prob: Number(info.confidence) || 0,
        valText: `${Math.round((Number(info.confidence) || 0) * 100)}%`,
        title:
          Object.entries(info.probs || {})
            .map(([k, v]) => `${k}=${Math.round(Number(v) * 100)}%`)
            .join(" · ") + (info.cutoff != null ? ` · cue at ${Math.round(Number(info.cutoff) * 100)}%` : ""),
        // Server-decided: on when this choice put a cue in front of the LLM.
        active: !!info.active,
      });
    });
    const binaries = msg.binaries || {};
    Object.entries(binaries).forEach(([name, info]) => {
      if (!info) return;
      const prob = Number(info.prob) || 0;
      const hasMargin = info.margin != null && Number.isFinite(Number(info.margin));
      const mVal = hasMargin ? Number(info.margin) : 0;
      const mStr = hasMargin ? ` ${mVal >= 0 ? "+" : ""}${mVal.toFixed(3)}` : "";
      rows.push({
        label: name.replaceAll("_", " "),
        prob,
        valText: `${Math.round(prob * 100)}%${mStr}`,
        title: `prob=${prob.toFixed(3)}${hasMargin ? ` · margin=${mVal.toFixed(4)}` : ""}${info.on != null ? ` · on ${Number(info.on).toFixed(2)} / off ${Number(info.off).toFixed(2)}` : ""} · active=${!!info.active}`,
        active: !!info.active,
      });
    });
    const scores = msg.scores || {};
    if (scores.engagement != null) {
      const eng = Number(scores.engagement);
      rows.push({
        label: `engagement (${eng.toFixed(1)}/5)`,
        prob: Math.max(0, Math.min(1, (eng - 1) / 4)),
        valText: `${eng.toFixed(1)}/5`,
        title: `engagement score ${eng.toFixed(2)} / 5.0 (shown here only; not sent to the LLM)`,
        active: false,
      });
    }

    els.vdBars.innerHTML = "";
    rows.forEach((r) => {
      const row = document.createElement("div");
      row.className = "vd-row";
      if (r.title) row.title = r.title;
      const lbl = document.createElement("span");
      lbl.className = "vd-label";
      lbl.textContent = r.label;
      const track = document.createElement("div");
      track.className = "vd-track";
      const fill = document.createElement("div");
      fill.className = "vd-fill" + (r.active ? " active" : "");
      fill.style.width = `${Math.max(2, Math.min(100, r.prob * 100)).toFixed(0)}%`;
      track.appendChild(fill);
      const val = document.createElement("span");
      val.className = "vd-val mono";
      val.textContent = r.valText;
      row.appendChild(lbl);
      row.appendChild(track);
      row.appendChild(val);
      els.vdBars.appendChild(row);
    });
  }

  function findActiveLlmInfo() {
    const id = currentConfig.model || els.llmModelSelect.value;
    return llmModelsCatalog.find((m) => m.id === id) || null;
  }

  function findActiveTtsInfo() {
    const id = currentConfig.tts_model || els.ttsModelSelect.value;
    return ttsModelsCatalog.find((m) => m.id === id) || null;
  }

  function renderModelSelectors() {
    const activeLlm = currentConfig.model || "";
    els.llmModelSelect.innerHTML = "";
    const llmSeen = new Set();
    llmModelsCatalog.forEach((m) => {
      llmSeen.add(m.id);
      const opt = document.createElement("option");
      opt.value = m.id;
      const tags = [];
      if (m.supports_vision) tags.push("VLM");
      if (m.supports_layer_contrast) tags.push("DoLa");
      if (m.speculative_drafter) tags.push("MTP");
      const dot = m.resident ? "● " : "○ ";
      opt.textContent = `${dot}${m.id}${tags.length ? ` [${tags.join("·")}]` : ""}`;
      els.llmModelSelect.appendChild(opt);
    });
    if (activeLlm && !llmSeen.has(activeLlm)) {
      const opt = document.createElement("option");
      opt.value = activeLlm;
      opt.textContent = activeLlm;
      els.llmModelSelect.appendChild(opt);
    }
    if (activeLlm) els.llmModelSelect.value = activeLlm;

    const llmInfo = findActiveLlmInfo();
    if (llmInfo) {
      els.llmModelHint.textContent = llmInfo.resident ? "resident" : "cold";
      const dolaSupported = !!llmInfo.supports_layer_contrast;
      els.samplerLayerContrast.disabled = !dolaSupported;
      els.layerContrastField.classList.toggle("is-disabled", !dolaSupported);
      const sd = llmInfo.sampler_defaults || {};
      els.samplerTemperature.placeholder = sd.temperature != null ? `auto (${sd.temperature})` : "auto";
      els.samplerTopP.placeholder = sd.top_p != null ? `auto (${sd.top_p})` : "auto";
      els.samplerTopK.placeholder = sd.top_k != null ? `auto (${sd.top_k})` : "auto";
      els.samplerMinP.placeholder = sd.min_p != null ? `auto (${sd.min_p})` : "auto";
      els.samplerPresencePenalty.placeholder =
        sd.presence_penalty != null ? `auto (${sd.presence_penalty})` : "auto";
      if (els.samplerMaxTokens) {
        els.samplerMaxTokens.placeholder = sd.max_tokens != null ? `auto (${sd.max_tokens})` : "auto";
      }
    } else {
      els.llmModelHint.textContent = "";
      els.samplerLayerContrast.disabled = false;
      els.layerContrastField.classList.remove("is-disabled");
      if (els.samplerMaxTokens) els.samplerMaxTokens.placeholder = "auto";
    }

    const activeEffort = currentConfig.reasoning_effort || "";
    els.reasoningEffortSelect.innerHTML = "";
    const autoOpt = document.createElement("option");
    autoOpt.value = "";
    autoOpt.textContent = "auto";
    els.reasoningEffortSelect.appendChild(autoOpt);
    const depthVals = llmInfo && Array.isArray(llmInfo.thinking_depth_values) ? llmInfo.thinking_depth_values : [];
    const effortSeen = new Set([""]);
    depthVals.forEach((v) => {
      effortSeen.add(v);
      const opt = document.createElement("option");
      opt.value = v;
      opt.textContent = v;
      els.reasoningEffortSelect.appendChild(opt);
    });
    if (activeEffort && !effortSeen.has(activeEffort)) {
      const opt = document.createElement("option");
      opt.value = activeEffort;
      opt.textContent = activeEffort;
      els.reasoningEffortSelect.appendChild(opt);
    }
    els.reasoningEffortSelect.value = activeEffort;
    els.reasoningEffortSelect.disabled = !!(llmInfo && !llmInfo.supports_reasoning_effort);

    const thinkingSupported = llmInfo ? !!llmInfo.supports_thinking : true;
    const budgetSupported = llmInfo ? !!llmInfo.supports_thinking_budget : true;
    if (els.thinkingToggle) {
      els.thinkingToggle.disabled = !thinkingSupported;
      const tParent = els.thinkingToggle.closest(".toggle");
      if (tParent) tParent.classList.toggle("is-disabled", !thinkingSupported);
    }
    if (els.thinkingBudget) {
      els.thinkingBudget.disabled = !budgetSupported;
      const bParent = els.thinkingBudget.closest(".field");
      if (bParent) bParent.classList.toggle("is-disabled", !budgetSupported);
    }

    const activeTtsModel = currentConfig.tts_model || "";
    els.ttsModelSelect.innerHTML = "";
    const ttsSeen = new Set();
    ttsModelsCatalog.forEach((m) => {
      ttsSeen.add(m.id);
      const opt = document.createElement("option");
      opt.value = m.id;
      const dot = m.resident ? "● " : "○ ";
      const kind = m.tts_model_type ? ` [${m.tts_model_type}]` : "";
      opt.textContent = `${dot}${m.id}${kind}`;
      els.ttsModelSelect.appendChild(opt);
    });
    if (activeTtsModel && !ttsSeen.has(activeTtsModel)) {
      const opt = document.createElement("option");
      opt.value = activeTtsModel;
      opt.textContent = activeTtsModel;
      els.ttsModelSelect.appendChild(opt);
    }
    if (activeTtsModel) els.ttsModelSelect.value = activeTtsModel;

    const ttsInfo = findActiveTtsInfo();
    const voices = ttsInfo && Array.isArray(ttsInfo.voices) ? ttsInfo.voices : [];
    const builtinVoices = ttsInfo && Array.isArray(ttsInfo.builtin_voices) ? ttsInfo.builtin_voices : null;
    const regVoices = ttsInfo && Array.isArray(ttsInfo.registered_voices) ? ttsInfo.registered_voices : [];
    els.ttsModelHint.textContent = ttsInfo
      ? `${ttsInfo.resident ? "resident" : "cold"}${ttsInfo.sample_rate ? ` · ${Math.round(ttsInfo.sample_rate / 1000)}kHz` : ""}${ttsInfo.supports_voice_cloning && ttsInfo.supports_instruct ? " · clone+style" : ""}`
      : "";
    if (builtinVoices && regVoices.length > 0) {
      els.ttsVoiceHint.textContent = `${builtinVoices.length} built-in · ${regVoices.length} cloned`;
    } else {
      els.ttsVoiceHint.textContent = voices.length > 0 ? `${voices.length} speakers` : "";
    }

    const instructSupported = ttsInfo ? !!ttsInfo.supports_instruct : true;
    const prosodySupported = !!(
      ttsInfo &&
      ttsInfo.supports_prosody &&
      Array.isArray(ttsInfo.prosody_axes) &&
      ttsInfo.prosody_axes.length > 0
    );
    const maxInstruct = (ttsInfo && ttsInfo.max_instruct_chars) || 512;
    els.ttsInstructInput.maxLength = maxInstruct;
    els.ttsInstructInput.disabled = !instructSupported;
    els.ttsInstructField.classList.toggle("is-disabled", !instructSupported);
    if (!instructSupported && ttsInfo) {
      els.ttsInstructHint.textContent = `unsupported (${ttsInfo.tts_model_type || "model"})`;
    } else {
      const curLen = (els.ttsInstructInput.value || "").trim().length;
      els.ttsInstructHint.textContent = curLen > 0 ? `${curLen}/${maxInstruct}` : "off (blank)";
    }
    if (els.moodSteeringToggle && els.moodSteeringField) {
      const moodOk = instructSupported || prosodySupported;
      els.moodSteeringToggle.disabled = !moodOk;
      els.moodSteeringField.classList.toggle("is-disabled", !moodOk);
      els.moodSteeringField.title = prosodySupported
        ? "Steers per-reply vocal mood via zero-prefix-miss L8..L20 prosody vectors"
        : moodOk
          ? "Lets CustomVoice speakers pick a per-reply vocal mood (laughing, excited, whispered, etc.)"
          : `Unsupported on ${ttsInfo?.tts_model_type || "current"} TTS model`;
    }
    renderProsodySliders(ttsInfo);

    const activeVoice = currentConfig.tts_voice || "default";
    els.ttsVoiceSelect.innerHTML = "";
    const defOpt = document.createElement("option");
    defOpt.value = "default";
    defOpt.textContent = voices.length > 0 ? `default (${voices[0]})` : "default";
    els.ttsVoiceSelect.appendChild(defOpt);
    const voiceSeen = new Set(["default"]);
    voices.forEach((v) => {
      voiceSeen.add(v);
      const opt = document.createElement("option");
      opt.value = v;
      opt.textContent = v;
      els.ttsVoiceSelect.appendChild(opt);
    });
    if (activeVoice && !voiceSeen.has(activeVoice)) {
      const opt = document.createElement("option");
      opt.value = activeVoice;
      opt.textContent = activeVoice;
      els.ttsVoiceSelect.appendChild(opt);
    }
    els.ttsVoiceSelect.value = activeVoice;
  }

  let prosodyDebounce = null;
  let prosodyOrder = [];
  function readProsodyDraft() {
    const out = {};
    if (!els.ttsProsodySliders) return out;
    const ttsInfo = findActiveTtsInfo();
    const maxAxes =
      ttsInfo && Number.isFinite(Number(ttsInfo.max_prosody_axes)) && Number(ttsInfo.max_prosody_axes) > 0
        ? Number(ttsInfo.max_prosody_axes)
        : null;
    els.ttsProsodySliders.querySelectorAll("input[data-axis]").forEach((inp) => {
      const val = parseFloat(inp.value);
      if (Number.isFinite(val) && Math.abs(val) >= 0.01) {
        out[inp.dataset.axis] = Math.round(val * 100) / 100;
      }
    });
    if (maxAxes && Object.keys(out).length > maxAxes) {
      const keep = new Set(prosodyOrder.filter((k) => k in out).slice(-maxAxes));
      for (const k of Object.keys(out)) {
        if (keep.size >= maxAxes) break;
        keep.add(k);
      }
      els.ttsProsodySliders.querySelectorAll("input[data-axis]").forEach((inp) => {
        if (!keep.has(inp.dataset.axis) && inp.dataset.axis in out) {
          delete out[inp.dataset.axis];
          inp.value = "0";
          const valSpan = inp.nextElementSibling;
          if (valSpan) valSpan.textContent = "+0.0";
        }
      });
    }
    return out;
  }

  function updateProsodyHint(weights, maxAxes = null) {
    if (!els.ttsProsodyHint) return;
    const active = Object.entries(weights || {}).filter(([, v]) => Math.abs(Number(v)) >= 0.01);
    const capNote = maxAxes && active.length >= maxAxes ? ` (max ${maxAxes})` : "";
    els.ttsProsodyHint.textContent = active.length
      ? `${active.map(([k, v]) => `${k} ${Number(v) >= 0 ? "+" : ""}${Number(v).toFixed(1)}`).join(" · ")}${capNote}`
      : "neutral (0)";
  }

  function renderProsodySliders(ttsInfo) {
    if (!els.ttsProsodySection || !els.ttsProsodySliders) return;
    const axes =
      ttsInfo && ttsInfo.supports_prosody && Array.isArray(ttsInfo.prosody_axes)
        ? ttsInfo.prosody_axes
        : [];
    if (axes.length === 0) {
      els.ttsProsodySection.classList.add("hidden");
      return;
    }
    els.ttsProsodySection.classList.remove("hidden");
    const minW = Number.isFinite(Number(ttsInfo.prosody_weight_min)) ? Number(ttsInfo.prosody_weight_min) : -2.0;
    const maxW = Number.isFinite(Number(ttsInfo.prosody_weight_max)) ? Number(ttsInfo.prosody_weight_max) : 2.0;
    const maxAxes =
      Number.isFinite(Number(ttsInfo.max_prosody_axes)) && Number(ttsInfo.max_prosody_axes) > 0
        ? Number(ttsInfo.max_prosody_axes)
        : null;
    const activeWeights =
      currentConfig.tts_prosody && typeof currentConfig.tts_prosody === "object"
        ? currentConfig.tts_prosody
        : {};
    const existingKey = els.ttsProsodySliders.dataset.axesKey || "";
    const nextKey = `${axes.join(",")}|${minW}|${maxW}|${maxAxes ?? ""}`;
    if (existingKey !== nextKey) {
      els.ttsProsodySliders.dataset.axesKey = nextKey;
      els.ttsProsodySliders.innerHTML = "";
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
          const v = parseFloat(input.value) || 0;
          valSpan.textContent = `${v >= 0 ? "+" : ""}${v.toFixed(1)}`;
          if (Math.abs(v) >= 0.01) {
            prosodyOrder = prosodyOrder.filter((k) => k !== axis);
            prosodyOrder.push(axis);
          } else {
            prosodyOrder = prosodyOrder.filter((k) => k !== axis);
          }
          const draft = readProsodyDraft();
          currentConfig.tts_prosody = draft;
          updateProsodyHint(draft, maxAxes);
          clearTimeout(prosodyDebounce);
          prosodyDebounce = setTimeout(() => {
            sendJson({ type: "set_config", tts_prosody: draft });
          }, 180);
        });
        row.appendChild(name);
        row.appendChild(input);
        row.appendChild(valSpan);
        els.ttsProsodySliders.appendChild(row);
      });
    }
    els.ttsProsodySliders.querySelectorAll("input[data-axis]").forEach((inp) => {
      if (document.activeElement === inp) return;
      const v = Number(activeWeights[inp.dataset.axis] || 0);
      inp.value = String(v);
      const valSpan = inp.nextElementSibling;
      if (valSpan) valSpan.textContent = `${v >= 0 ? "+" : ""}${v.toFixed(1)}`;
    });
    updateProsodyHint(activeWeights, maxAxes);
  }

  function updateControlSummaries() {
    const parts = [];
    if (currentConfig.temperature != null) parts.push(`T ${currentConfig.temperature}`);
    if (currentConfig.top_p != null) parts.push(`p ${currentConfig.top_p}`);
    if (currentConfig.layer_contrast != null && currentConfig.layer_contrast > 0) {
      parts.push(`DoLa ${currentConfig.layer_contrast}`);
    }
    if (parts.length === 0) parts.push("heylook defaults");
    if (currentConfig.max_tokens != null) parts.push(`max ${currentConfig.max_tokens}`);
    els.samplerSummary.textContent = parts.join(" · ");

    const voice = currentConfig.tts_voice || "default";
    const c1 = currentConfig.first_chunk_min_chars ?? 24;
    const c2 = currentConfig.chunk_min_chars ?? 40;
    const c3 = currentConfig.chunk_max_chars ?? 160;
    els.ttsChunkSummary.textContent = `${voice} · ${c1}/${c2}/${c3} ch`;
  }

  function setInputValueSafe(el, val, force) {
    if (!force && document.activeElement === el) return;
    el.value = val == null ? "" : String(val);
  }

  function applyConfigToControls(msg, { forceInputs = false } = {}) {
    const prevPersonaId = (currentConfig.persona && currentConfig.persona.id) || "";
    const nextPersonaId = (msg.persona && msg.persona.id) || "";
    const personaChanged = !!(nextPersonaId && nextPersonaId !== prevPersonaId);
    const useForce = forceInputs || forceNextConfigSync || personaChanged;
    forceNextConfigSync = false;
    currentConfig = { ...currentConfig, ...msg };
    const isDumb = msg.dumb_mode != null ? !!msg.dumb_mode : !!currentConfig.dumb_mode;
    if (msg.persona) {
      if (![...els.personaSelect.options].some((o) => o.value === msg.persona.id)) {
        const opt = document.createElement("option");
        opt.value = msg.persona.id;
        opt.textContent = msg.persona.tagline
          ? `${msg.persona.name} — ${msg.persona.tagline}`
          : msg.persona.name;
        els.personaSelect.appendChild(opt);
      }
      els.personaSelect.value = msg.persona.id;
      setInputValueSafe(els.systemPrompt, msg.persona.system_prompt, useForce);
      const baseBadge = msg.persona.badge || "WIDE · 1.00x";
      els.frameBadge.textContent = isDumb ? `${baseBadge} · DUMB AI` : baseBadge;
    } else if (msg.dumb_mode != null && currentConfig.persona) {
      const baseBadge = currentConfig.persona.badge || "WIDE · 1.00x";
      els.frameBadge.textContent = isDumb ? `${baseBadge} · DUMB AI` : baseBadge;
    }
    if (els.dumbModeToggle) {
      els.dumbModeToggle.checked = isDumb;
    }
    if (els.moodSteeringToggle && msg.dynamic_emotion_instruct != null) {
      els.moodSteeringToggle.checked = !!msg.dynamic_emotion_instruct;
    }
    if (els.dumbModeBtn) {
      els.dumbModeBtn.textContent = isDumb ? "Dumb AI: ON" : "Dumb AI: OFF";
      els.dumbModeBtn.classList.toggle("btn-primary", isDumb);
      els.dumbModeBtn.classList.toggle("active", isDumb);
      els.dumbModeBtn.classList.toggle("btn-ghost", !isDumb);
    }
    if (msg.save_conversations != null) {
      const saveOn = !!msg.save_conversations;
      if (els.saveConversationsToggle) {
        els.saveConversationsToggle.checked = saveOn;
      }
      if (els.saveChatBtn) {
        els.saveChatBtn.textContent = saveOn ? "Save chat: ON" : "Save chat: OFF";
        els.saveChatBtn.setAttribute("aria-pressed", saveOn ? "true" : "false");
        els.saveChatBtn.classList.toggle("btn-primary", saveOn);
        els.saveChatBtn.classList.toggle("active", saveOn);
        els.saveChatBtn.classList.toggle("btn-ghost", !saveOn);
      }
    }
    if (msg.tts_instruct !== undefined) {
      setInputValueSafe(els.ttsInstructInput, msg.tts_instruct, useForce);
    } else if (msg.persona && msg.persona.tts_instruct !== undefined) {
      setInputValueSafe(els.ttsInstructInput, msg.persona.tts_instruct, useForce);
    }
    if (msg.thinking_enabled != null) {
      els.thinkingToggle.checked = !!msg.thinking_enabled;
      els.thinkingParamsRow.style.opacity = msg.thinking_enabled ? "1" : "0.65";
    }
    if (msg.vision_enabled != null) els.visionToggle.checked = !!msg.vision_enabled;
    if (msg.vision_mode != null && els.visionModeSelect) {
      els.visionModeSelect.value = msg.vision_mode;
    }
    if (msg.avatar_awareness_mode != null && els.avatarAwarenessSelect) {
      els.avatarAwarenessSelect.value = msg.avatar_awareness_mode;
    }
    if (msg.pause_classifier_during_speech != null && els.pauseVisionSpeechToggle) {
      els.pauseVisionSpeechToggle.checked = !!msg.pause_classifier_during_speech;
    }
    updateVisionGeometry(msg);
    if (msg.chunking_enabled != null) els.chunkingToggle.checked = !!msg.chunking_enabled;
    if (msg.show_inpaint_box != null) els.inpaintBoxToggle.checked = !!msg.show_inpaint_box;
    if (msg.vision_max_edge != null) {
      visionMaxEdge = Number(msg.vision_max_edge) || 512;
      setInputValueSafe(els.visionMaxEdgeInput, visionMaxEdge, useForce);
    }

    setInputValueSafe(els.samplerTemperature, currentConfig.temperature, useForce);
    setInputValueSafe(els.samplerTopP, currentConfig.top_p, useForce);
    setInputValueSafe(els.samplerTopK, currentConfig.top_k, useForce);
    setInputValueSafe(els.samplerMinP, currentConfig.min_p, useForce);
    setInputValueSafe(els.samplerPresencePenalty, currentConfig.presence_penalty, useForce);
    setInputValueSafe(els.samplerLayerContrast, currentConfig.layer_contrast, useForce);
    setInputValueSafe(els.samplerMaxTokens, currentConfig.max_tokens, useForce);
    setInputValueSafe(els.thinkingBudget, currentConfig.thinking_budget_tokens, useForce);
    setInputValueSafe(els.thinkingMaxWait, currentConfig.thinking_max_wait_seconds, useForce);
    setInputValueSafe(els.chunkFirstMin, currentConfig.first_chunk_min_chars, useForce);
    setInputValueSafe(els.chunkMin, currentConfig.chunk_min_chars, useForce);
    setInputValueSafe(els.chunkMax, currentConfig.chunk_max_chars, useForce);

    renderModelSelectors();
    updateControlSummaries();
  }

  async function refreshModelsCatalog() {
    try {
      const data = await fetchModelsCatalog();
      llmModelsCatalog = Array.isArray(data.models) ? data.models : [];
      ttsModelsCatalog = Array.isArray(data.tts_models) ? data.tts_models : [];
      renderModelSelectors();
    } catch (_) {}
  }

  const SYSTEM_PRESET_SOURCE_LABELS = {
    heylook_seeded: "heylook",
    heylook_custom: "heylook (edited)",
    builtin: "built-in",
    builtin_fallback_empty: "built-in (empty preset)",
    builtin_fallback_oversized: "built-in (too large)",
  };

  function renderSystemPresets(presets, lastError = null) {
    if (!els.systemPresetsStatus) return;
    const rows = Array.isArray(presets) ? presets : [];
    const errText = typeof lastError === "string" && lastError.trim() ? lastError.trim() : "";
    els.systemPresetsStatus.title = errText || "";
    if (rows.length === 0) {
      els.systemPresetsStatus.textContent = errText ? `System presets: error (${errText.slice(0, 60)})` : "System presets: --";
      return;
    }
    const summary = rows
      .map((r) => {
        const label =
          r.key === "character_draft"
            ? "Draft"
            : r.key === "character_edit"
              ? "Edit"
              : r.key === "character_guided_question"
                ? "Guided Q"
                : r.key === "character_guided_synthesize"
                  ? "Guided Build"
                  : r.key === "memory_dream"
                    ? "Dream"
                    : r.key;
        const srcLabel = SYSTEM_PRESET_SOURCE_LABELS[r.source] || r.source;
        const tag = r.has_params ? `${srcLabel} + params` : srcLabel;
        return `${label}: ${tag}`;
      })
      .join(" · ");
    els.systemPresetsStatus.textContent = errText
      ? `System presets: ${summary} · sync error: ${errText.slice(0, 50)}`
      : `System presets: ${summary}`;
  }

  function applyReloadPresetBtnState(data) {
    if (!els.reloadSystemPresetsBtn) return;
    const avail = !!(data && data.available);
    const canReload = !(data && data.can_reload === false);
    els.reloadSystemPresetsBtn.disabled = !avail || !canReload;
    els.reloadSystemPresetsBtn.title = !canReload
      ? "Admin role required to reload system presets"
      : !avail
        ? "heylook backend is unavailable"
        : "Reload Talking Head system presets from heylook";
  }

  async function refreshSystemPresets() {
    try {
      const data = await fetchSystemPresets();
      renderSystemPresets(data.presets, data.last_error);
      applyReloadPresetBtnState(data);
    } catch (_) {}
  }

  async function refreshTelemetryHistory() {
    if (!els.telemetryHistoryBody) return;
    try {
      const q = els.telemetrySearch?.value || "";
      const triggerKind = els.telemetryTriggerFilter?.value || "";
      const data = await fetchTelemetryTurns(35, { q, triggerKind });
      const rows = Array.isArray(data.turns) ? data.turns : [];
      if (els.telemetrySummary && data.summary) {
        const s = data.summary;
        const kvPct = s.cache_hit_rate != null ? `${Math.round(s.cache_hit_rate * 100)}% KV` : "-- KV";
        const ttft = s.avg_ttft_ms != null ? `${s.avg_ttft_ms}ms TTFT` : "-- TTFT";
        els.telemetrySummary.textContent = `${s.count || 0} turns · ${ttft} · ${kvPct}`;
      }
      els.telemetryHistoryBody.innerHTML = "";
      if (els.telemetryDeleteAllBtn) {
        els.telemetryDeleteAllBtn.disabled = rows.length === 0 && !q && !triggerKind;
      }
      rows.forEach((r) => {
        const tr = document.createElement("tr");
        const cells = [
          [r.id, true],
          [r.trigger_kind, false],
          [r.stt_ms ?? "--", true],
          [r.llm_ttft_ms ?? "--", true],
          [r.tts_first_audio_ms ?? "--", true],
          [r.e2e_first_frame_ms ?? "--", true],
          [r.llm_cache_outcome || "--", true],
          [r.status, false],
        ];
        cells.forEach(([val, isMono]) => {
          const td = document.createElement("td");
          if (isMono) td.className = "mono";
          td.textContent = val == null ? "--" : String(val);
          tr.appendChild(td);
        });
        const actTd = document.createElement("td");
        if (r.session_id) {
          const delBtn = document.createElement("button");
          delBtn.type = "button";
          delBtn.className = "btn btn-ghost btn-xs telemetry-del-btn";
          delBtn.textContent = "×";
          delBtn.title = "Permanently delete this saved conversation";
          delBtn.setAttribute("aria-label", `Delete conversation ${r.session_id}`);
          delBtn.addEventListener("click", async () => {
            const ok = await confirmAction({
              title: "Delete this conversation?",
              message: "All saved turns and timings in this conversation will be permanently erased. Saved memories are kept.",
              confirmLabel: "Delete",
            });
            if (!ok) return;
            try {
              await deleteSavedSession(r.session_id);
              logEvent(`Deleted saved conversation ${r.session_id}`);
              await refreshTelemetryHistory();
              onConversationsChanged?.();
            } catch (err) {
              logEvent(`Delete conversation failed: ${err.message}`);
            }
          });
          actTd.appendChild(delBtn);
        }
        tr.appendChild(actTd);
        els.telemetryHistoryBody.appendChild(tr);
      });
    } catch (_) {}
  }

  function bindNumericInput(el, key, { isInt = false, allowNull = true } = {}) {
    let timer = null;
    const push = () => {
      const raw = el.value.trim();
      if (raw === "") {
        if (!allowNull) return;
        sendJson({ type: "set_config", [key]: null });
        return;
      }
      const num = isInt ? parseInt(raw, 10) : parseFloat(raw);
      if (!Number.isFinite(num)) return;
      sendJson({ type: "set_config", [key]: num });
    };
    el.addEventListener("input", () => {
      clearTimeout(timer);
      timer = setTimeout(push, 260);
    });
    el.addEventListener("change", () => {
      clearTimeout(timer);
      push();
    });
  }

  function bindEvents() {
    els.personaSelect.addEventListener("change", () => {
      forceNextConfigSync = true;
      sendJson({ type: "set_config", persona_id: els.personaSelect.value });
    });

    els.llmModelSelect.addEventListener("change", () => {
      const model = els.llmModelSelect.value;
      if (!model) return;
      currentConfig.model = model;
      renderModelSelectors();
      sendJson({ type: "set_config", model });
    });

    els.ttsModelSelect.addEventListener("change", () => {
      const ttsModel = els.ttsModelSelect.value;
      if (!ttsModel) return;
      currentConfig.tts_model = ttsModel;
      const nextInfo = ttsModelsCatalog.find((m) => m.id === ttsModel);
      const nextVoices = nextInfo && Array.isArray(nextInfo.voices) ? nextInfo.voices : [];
      const payload = { type: "set_config", tts_model: ttsModel };
      if (
        nextInfo &&
        currentConfig.tts_voice &&
        currentConfig.tts_voice !== "default" &&
        !nextVoices.includes(currentConfig.tts_voice)
      ) {
        currentConfig.tts_voice = "default";
        payload.tts_voice = "default";
      }
      renderModelSelectors();
      updateControlSummaries();
      sendJson(payload);
    });

    els.ttsVoiceSelect.addEventListener("change", () => {
      const voice = els.ttsVoiceSelect.value || "default";
      currentConfig.tts_voice = voice;
      updateControlSummaries();
      sendJson({ type: "set_config", tts_voice: voice });
    });

    els.reasoningEffortSelect.addEventListener("change", () => {
      sendJson({ type: "set_config", reasoning_effort: els.reasoningEffortSelect.value || null });
    });

    bindNumericInput(els.samplerTemperature, "temperature");
    bindNumericInput(els.samplerTopP, "top_p");
    bindNumericInput(els.samplerTopK, "top_k", { isInt: true });
    bindNumericInput(els.samplerMinP, "min_p");
    bindNumericInput(els.samplerPresencePenalty, "presence_penalty");
    bindNumericInput(els.samplerLayerContrast, "layer_contrast");
    bindNumericInput(els.samplerMaxTokens, "max_tokens", { isInt: true });
    bindNumericInput(els.thinkingBudget, "thinking_budget_tokens", { isInt: true, allowNull: false });
    bindNumericInput(els.thinkingMaxWait, "thinking_max_wait_seconds");
    bindNumericInput(els.chunkFirstMin, "first_chunk_min_chars", { isInt: true, allowNull: false });
    bindNumericInput(els.chunkMin, "chunk_min_chars", { isInt: true, allowNull: false });
    bindNumericInput(els.chunkMax, "chunk_max_chars", { isInt: true, allowNull: false });
    bindNumericInput(els.visionMaxEdgeInput, "vision_max_edge", { isInt: true, allowNull: false });

    els.resetHeylookBtn.addEventListener("click", () => {
      forceNextConfigSync = true;
      sendJson({ type: "set_config", reset_samplers: "heylook_defaults" });
    });

    els.resetConfigBtn.addEventListener("click", () => {
      forceNextConfigSync = true;
      sendJson({ type: "set_config", reset_samplers: "config" });
    });

    els.retuneBtn.addEventListener("click", async () => {
      els.retuneBtn.disabled = true;
      els.controlsStatus.textContent = "running /api/tune...";
      logEvent("Running empirical /api/tune probe against heylook...");
      try {
        // No probe_vision key: the server then probes the camera path whenever the model
        // supports vision, which is what tells us whether a vision mode defeats its cache.
        const report = await triggerTune({
          model: currentConfig.model || null,
          probe_tts: true,
          dry_run: false,
        });
        const m = report.metrics || {};
        logEvent(`Re-tune complete: warm_ttft=${m.warm_ttft_ms ?? "--"} ms, gen=${m.warm_generation_tps ?? "--"} tok/s`);
        if (Array.isArray(report.report_lines) && report.report_lines.length > 0) {
          for (const line of report.report_lines) {
            if (line && line.trim()) logEvent(`Tune: ${line}`);
          }
        } else {
          for (const rec of report.recommendations || []) {
            logEvent(`Tuner: ${typeof rec === "string" ? rec : JSON.stringify(rec)}`);
          }
        }
        const live = report.live_apply || {};
        for (const key of ["live", "new_sessions", "restart", "kept_explicit"]) {
          const items = live[key];
          if (Array.isArray(items) && items.length > 0) {
            logEvent(`Tuner applied (${key.replace("_", " ")}): ${items.join(", ")}`);
          }
        }
        await refreshModelsCatalog();
      } catch (err) {
        logEvent(`Re-tune failed: ${err.message}`);
      } finally {
        els.retuneBtn.disabled = false;
        els.controlsStatus.textContent = "changes apply next turn";
      }
    });

    if (els.reloadSystemPresetsBtn) {
      els.reloadSystemPresetsBtn.addEventListener("click", async () => {
        els.reloadSystemPresetsBtn.disabled = true;
        try {
          const data = await reloadSystemPresets();
          renderSystemPresets(data.presets, data.last_error);
          applyReloadPresetBtnState(data);
          const summary = (data.presets || []).map((p) => `${p.key}=${p.source}`).join(", ");
          if (data.last_error) {
            logEvent(`System preset reload failed (${data.last_error})`);
          } else {
            logEvent(`Reloaded Talking Head system presets (${summary || "none"})`);
          }
        } catch (err) {
          logEvent(`Reload system presets failed: ${err.message}`);
          els.reloadSystemPresetsBtn.disabled = false;
        }
      });
    }

    els.thinkingToggle.addEventListener("change", () => {
      sendJson({ type: "set_config", thinking_enabled: els.thinkingToggle.checked });
    });
    els.chunkingToggle.addEventListener("change", () => {
      sendJson({ type: "set_config", chunking_enabled: els.chunkingToggle.checked });
    });
    els.visionToggle.addEventListener("change", () => {
      onToggleWebcam(els.visionToggle.checked);
    });
    if (els.visionModeSelect) {
      els.visionModeSelect.addEventListener("change", () => {
        const mode = els.visionModeSelect.value || "off";
        if (onSetVisionMode) {
          onSetVisionMode(mode);
        } else {
          sendJson({ type: "set_config", vision_mode: mode, vision_enabled: mode !== "off" });
        }
      });
    }
    if (els.avatarAwarenessSelect) {
      els.avatarAwarenessSelect.addEventListener("change", () => {
        sendJson({
          type: "set_config",
          avatar_awareness_mode: els.avatarAwarenessSelect.value || "auto",
        });
      });
    }
    if (els.pauseVisionSpeechToggle) {
      els.pauseVisionSpeechToggle.addEventListener("change", () => {
        sendJson({
          type: "set_config",
          pause_classifier_during_speech: els.pauseVisionSpeechToggle.checked,
        });
      });
    }
    els.inpaintBoxToggle.addEventListener("change", () => {
      sendJson({ type: "set_config", show_inpaint_box: els.inpaintBoxToggle.checked });
    });
    if (els.dumbModeToggle) {
      els.dumbModeToggle.addEventListener("change", () => {
        sendJson({ type: "set_config", dumb_mode: els.dumbModeToggle.checked });
      });
    }
    if (els.saveConversationsToggle) {
      els.saveConversationsToggle.addEventListener("change", () => {
        sendJson({ type: "set_config", save_conversations: els.saveConversationsToggle.checked });
      });
    }
    if (els.moodSteeringToggle) {
      els.moodSteeringToggle.addEventListener("change", () => {
        sendJson({ type: "set_config", dynamic_emotion_instruct: els.moodSteeringToggle.checked });
      });
    }

    if (els.ttsProsodyResetBtn) {
      els.ttsProsodyResetBtn.addEventListener("click", () => {
        clearTimeout(prosodyDebounce);
        prosodyOrder = [];
        currentConfig.tts_prosody = {};
        if (els.ttsProsodySliders) {
          els.ttsProsodySliders.querySelectorAll("input[data-axis]").forEach((inp) => {
            inp.value = "0";
            const valSpan = inp.nextElementSibling;
            if (valSpan) valSpan.textContent = "+0.0";
          });
        }
        updateProsodyHint({}, findActiveTtsInfo()?.max_prosody_axes ?? null);
        sendJson({ type: "set_config", tts_prosody: {} });
      });
    }

    let promptDebounce = null;
    els.systemPrompt.addEventListener("input", () => {
      clearTimeout(promptDebounce);
      promptDebounce = setTimeout(() => {
        sendJson({ type: "set_config", system_prompt: els.systemPrompt.value });
      }, 350);
    });

    let instructDebounce = null;
    const pushInstruct = () => {
      const val = els.ttsInstructInput.value.trim();
      const ttsInfo = findActiveTtsInfo();
      const maxInstruct = (ttsInfo && ttsInfo.max_instruct_chars) || 512;
      if (!els.ttsInstructInput.disabled) {
        els.ttsInstructHint.textContent = val.length > 0 ? `${val.length}/${maxInstruct}` : "off (blank)";
      }
      sendJson({ type: "set_config", tts_instruct: val });
    };
    els.ttsInstructInput.addEventListener("input", () => {
      clearTimeout(instructDebounce);
      instructDebounce = setTimeout(pushInstruct, 280);
    });
    els.ttsInstructInput.addEventListener("change", () => {
      clearTimeout(instructDebounce);
      pushInstruct();
    });

    if (els.telemetrySearch) {
      let telTimer = null;
      els.telemetrySearch.addEventListener("input", () => {
        clearTimeout(telTimer);
        telTimer = setTimeout(() => refreshTelemetryHistory(), 220);
      });
    }
    if (els.telemetryTriggerFilter) {
      els.telemetryTriggerFilter.addEventListener("change", () => {
        refreshTelemetryHistory();
      });
    }
    if (els.telemetryDeleteAllBtn) {
      els.telemetryDeleteAllBtn.addEventListener("click", async () => {
        const profileId = typeof getProfileId === "function" ? getProfileId() : "family";
        const ok = await confirmAction({
          title: "Delete all saved conversations?",
          message: "All saved conversations and turn history for this caller profile will be permanently erased from SQLite. Characters and memories are kept.",
          confirmLabel: "Delete all",
        });
        if (!ok) return;
        try {
          const res = await deleteSavedSessions({ profileId });
          logEvent(
            `Deleted ${res.deleted_sessions || 0} saved conversations (${res.deleted_turns || 0} turns)`
          );
          await refreshTelemetryHistory();
          onConversationsChanged?.();
        } catch (err) {
          logEvent(`Delete saved conversations failed: ${err.message}`);
        }
      });
    }

    if (els.downloadTraceBtn) {
      els.downloadTraceBtn.addEventListener("click", async () => {
        const turns = await fetchTelemetryTurns(50).catch(() => ({ turns: [] }));
        const blob = new Blob(
          [JSON.stringify({ config: currentConfig, events: traceBuffer, turns: turns.turns }, null, 2)],
          { type: "application/json" }
        );
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `talking-head-trace-${Date.now()}.json`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      });
    }
  }

  return {
    logEvent,
    updateMetrics,
    updateVisionTier,
    updateCallerAcoustics,
    applyConfigToControls,
    refreshModelsCatalog,
    refreshSystemPresets,
    refreshTelemetryHistory,
    bindEvents,
    renderVisionDecisions,
    updateVisionGeometry,
    getVisionGeometry: () => ({ ...visionGeometry }),
    getVisionMaxEdge: () => visionMaxEdge,
    setVisionMaxEdge: (v) => {
      visionMaxEdge = Number(v) || 512;
    },
  };
}
