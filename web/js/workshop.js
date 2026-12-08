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
  ingestMediaFile,
  patchCharacter,
  patchMemory,
  registerCharacterVoice,
} from "./api.js";

export function createWorkshopController({ els, sendJson, logEvent, getProfileId, onCastUpdated, onCallCharacter }) {
  let catalog = [];
  let selectedChar = null;
  let pendingPortraitB64 = null;
  let pendingPortraitSha = null;
  let pendingFullFrameSha = null;
  let pendingPortraitCrop = null;
  let pendingVoiceRefSha = null;
  let pendingVoiceTranscript = "";
  let auditionObjectUrl = null;

  function setStatus(msg) {
    if (els.wsStatus) els.wsStatus.textContent = msg;
  }

  function renderGrid() {
    if (!els.wsGrid) return;
    els.wsGrid.innerHTML = "";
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
      meta.textContent = `v${v.version_num || 1} · ${v.voice_id || "default"}${c.is_builtin ? " · built-in" : ""}`;
      info.append(title, sub, meta);

      card.append(thumb, info);
      card.addEventListener("click", () => selectCharacter(c.id));
      els.wsGrid.appendChild(card);
    });
  }

  async function refreshCatalog(selectId = null) {
    const data = await fetchCharacters();
    catalog = Array.isArray(data.characters) ? data.characters : [];
    renderGrid();
    onCastUpdated?.(catalog);
    const hasSelected = selectedChar && catalog.some((c) => c.id === selectedChar.id);
    const targetId = selectId || (hasSelected ? selectedChar.id : null) || (catalog[0] && catalog[0].id);
    if (targetId) {
      await selectCharacter(targetId);
    } else {
      selectedChar = null;
      els.wsCharTitle.textContent = "Character Workshop";
      els.wsCharMeta.textContent = "No characters";
      if (els.wsDeleteBtn) els.wsDeleteBtn.classList.add("hidden");
    }
  }

  async function selectCharacter(charId) {
    const char = await fetchCharacter(charId);
    selectedChar = char;
    pendingPortraitB64 = null;
    pendingPortraitSha = null;
    pendingFullFrameSha = null;
    pendingPortraitCrop = null;
    pendingVoiceRefSha = null;
    pendingVoiceTranscript = "";
    if (els.wsIngestPanel) els.wsIngestPanel.classList.add("hidden");
    if (els.wsIngestCandidates) els.wsIngestCandidates.innerHTML = "";
    if (els.wsIngestVoiceRow) els.wsIngestVoiceRow.classList.add("hidden");
    if (els.wsAuditionAudio) els.wsAuditionAudio.classList.add("hidden");
    const v = char.active_version || {};

    els.wsCharTitle.textContent = v.name || char.display_name;
    els.wsCharMeta.textContent = `id=${char.id} · slug=${char.slug} · v${v.version_num || 1} · rev=${char.row_version} · memories=${char.memory_count || 0}`;
    if (els.wsDeleteBtn) els.wsDeleteBtn.classList.toggle("hidden", !!char.is_builtin);
    els.wsName.value = v.name || "";
    els.wsTagline.value = v.tagline || "";
    els.wsGreeting.value = v.greeting || "";
    els.wsBadge.value = v.badge || "CUSTOM · LIVE";
    els.wsSystemPrompt.value = v.system_prompt || "";
    if (els.wsVoiceMode) els.wsVoiceMode.value = v.voice_mode || "custom_voice";
    els.wsVoiceId.value = v.voice_id || "default";
    els.wsTtsInstruct.value = v.tts_instruct || "";
    els.wsSpeed.value = v.speech_speed ?? 1.0;
    if (els.wsPitch) els.wsPitch.value = v.speech_pitch_semitones ?? 0.0;
    if (els.wsVoiceFx) els.wsVoiceFx.value = v.voice_fx_preset || "none";

    if (char.portrait_url) {
      els.wsPortraitPreview.src = char.portrait_url;
      els.wsPortraitPreview.classList.remove("hidden");
    } else {
      els.wsPortraitPreview.classList.add("hidden");
    }

    renderGrid();
    await Promise.all([loadVersions(char.id), loadMemories(char.id)]);
    setStatus("loaded");
  }

  async function loadMemories(charId) {
    if (!els.wsMemoriesList) return;
    const pid = typeof getProfileId === "function" ? getProfileId() : "family";
    const data = await fetchCharacterMemories(charId, pid);
    const items = Array.isArray(data.memories) ? data.memories : [];
    if (selectedChar && selectedChar.id === charId) {
      selectedChar.memory_count = items.length;
      const v = selectedChar.active_version || {};
      els.wsCharMeta.textContent = `id=${selectedChar.id} · slug=${selectedChar.slug} · v${v.version_num || 1} · rev=${selectedChar.row_version} · memories=${items.length}`;
    }
    els.wsMemoriesList.innerHTML = "";
    if (items.length === 0) {
      const empty = document.createElement("div");
      empty.className = "muted mono";
      empty.textContent = "No active memories for this caller profile yet.";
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
      btn.textContent = "Archive";
      btn.addEventListener("click", async () => {
        try {
          await patchMemory(m.id, { row_version: m.row_version, active: false });
          await loadMemories(charId);
        } catch (err) {
          setStatus(`memory error: ${err.message}`);
        }
      });
      row.append(txt, btn);
      els.wsMemoriesList.appendChild(row);
    });
  }

  async function loadVersions(charId) {
    const data = await fetchCharacterVersions(charId);
    const versions = Array.isArray(data.versions) ? data.versions : [];
    els.wsVersionsList.innerHTML = "";
    versions.forEach((v) => {
      const row = document.createElement("div");
      row.className = "version-row" + (v.is_active ? " active" : "");
      const lbl = document.createElement("span");
      lbl.className = "mono";
      lbl.textContent = `v${v.version_num} · ${v.change_note || "edit"} (${v.created_at.slice(0, 16)})`;
      row.appendChild(lbl);
      if (!v.is_active) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn btn-ghost btn-sm";
        btn.textContent = "Activate";
        btn.addEventListener("click", async () => {
          try {
            const updated = await activateCharacterVersion(selectedChar.id, v.id, selectedChar.row_version);
            selectedChar = updated;
            await refreshCatalog(updated.id);
            logEvent(`Activated v${v.version_num} for ${updated.display_name}`);
          } catch (err) {
            setStatus(`error: ${err.message}`);
          }
        });
        row.appendChild(btn);
      } else {
        const tag = document.createElement("span");
        tag.className = "pill";
        tag.textContent = "active";
        row.appendChild(tag);
      }
      els.wsVersionsList.appendChild(row);
    });
  }

  function bindEvents() {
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
        setStatus("portrait staged (click Save New Version)");
      };
      reader.readAsDataURL(file);
    });

    if (els.wsMediaInput) {
      els.wsMediaInput.addEventListener("change", async () => {
        const file = els.wsMediaInput.files?.[0];
        if (!file) return;
        const framing = els.wsFramingSelect ? els.wsFramingSelect.value : "head_shoulders";
        setStatus(`ingesting ${file.name}...`);
        try {
          const res = await ingestMediaFile(file, { framing, transcribe: true });
          const portraits = Array.isArray(res.portraits) ? res.portraits : [];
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
            };
            portraits.forEach((cand, idx) => {
              const btn = document.createElement("button");
              btn.type = "button";
              btn.className = "ingest-thumb" + (idx === 0 ? " active" : "");
              btn.title = `${cand.timestamp_s}s · sharp=${cand.sharpness}`;
              const img = document.createElement("img");
              img.src = cand.portrait_url;
              img.alt = `Candidate ${idx + 1}`;
              btn.appendChild(img);
              btn.addEventListener("click", () => selectCandidate(cand, btn));
              els.wsIngestCandidates.appendChild(btn);
              if (idx === 0) selectCandidate(cand, btn);
            });
          }
          if (res.voice_clip && els.wsIngestVoiceRow && els.wsVoiceClipInfo) {
            pendingVoiceRefSha = res.voice_clip.voice_ref_sha256;
            pendingVoiceTranscript = res.voice_clip.transcript || "";
            if (els.wsIngestPanel) els.wsIngestPanel.classList.remove("hidden");
            els.wsIngestVoiceRow.classList.remove("hidden");
            els.wsVoiceClipInfo.textContent = `clean clip ${res.voice_clip.duration_s}s${pendingVoiceTranscript ? ` · "${pendingVoiceTranscript}"` : ""}`;
          } else if (els.wsIngestVoiceRow) {
            els.wsIngestVoiceRow.classList.add("hidden");
          }
          setStatus(`ingest ready (${res.duration_ms} ms) — click Save New Version`);
          logEvent(`Ingested ${file.name} (${portraits.length} frames${res.voice_clip ? " + voice clip" : ""})`);
        } catch (err) {
          setStatus(`ingest failed: ${err.message}`);
        } finally {
          els.wsMediaInput.value = "";
        }
      });
    }

    if (els.wsCloneVoiceBtn) {
      els.wsCloneVoiceBtn.addEventListener("click", async () => {
        if (!selectedChar || !pendingVoiceRefSha) return;
        setStatus("registering cloned voice...");
        try {
          const updated = await registerCharacterVoice(selectedChar.id, {
            row_version: selectedChar.row_version,
            voice_name: `${selectedChar.slug}_${pendingVoiceRefSha.slice(0, 6)}`,
            voice_ref_sha256: pendingVoiceRefSha,
            ref_text: pendingVoiceTranscript,
            register_on_heylook: true,
          });
          pendingVoiceRefSha = null;
          logEvent(`Registered cloned voice ${updated.active_version?.voice_id} (${updated.registered_model || "local"})`);
          await refreshCatalog(updated.id);
        } catch (err) {
          setStatus(`clone failed: ${err.message}`);
        }
      });
    }

    if (els.wsDraftBtn && els.wsIdeaInput) {
      els.wsDraftBtn.addEventListener("click", async () => {
        const idea = els.wsIdeaInput.value.trim();
        if (!idea) return;
        els.wsDraftBtn.disabled = true;
        setStatus("drafting with LLM...");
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
          setStatus("draft populated (review & Save New Version)");
          logEvent(`Drafted character persona from "${idea.slice(0, 48)}"`);
        } catch (err) {
          setStatus(`draft failed: ${err.message}`);
        } finally {
          els.wsDraftBtn.disabled = false;
        }
      });
    }

    if (els.wsAuditionBtn && els.wsAuditionAudio) {
      els.wsAuditionBtn.addEventListener("click", async () => {
        if (!selectedChar) return;
        els.wsAuditionBtn.disabled = true;
        setStatus("rendering audition...");
        try {
          const blob = await auditionCharacterVoice(selectedChar.id, {
            text: els.wsGreeting.value.trim(),
            voice_mode: els.wsVoiceMode ? els.wsVoiceMode.value : undefined,
            voice_id: els.wsVoiceId ? els.wsVoiceId.value.trim() : undefined,
            tts_instruct: els.wsTtsInstruct ? els.wsTtsInstruct.value.trim() : undefined,
            speech_speed: parseFloat(els.wsSpeed.value) || 1.0,
            speech_pitch_semitones: els.wsPitch ? (parseFloat(els.wsPitch.value) || 0.0) : 0.0,
            voice_fx_preset: els.wsVoiceFx ? els.wsVoiceFx.value : "none",
          });
          if (auditionObjectUrl) URL.revokeObjectURL(auditionObjectUrl);
          auditionObjectUrl = URL.createObjectURL(blob);
          els.wsAuditionAudio.src = auditionObjectUrl;
          els.wsAuditionAudio.classList.remove("hidden");
          await els.wsAuditionAudio.play().catch(() => {});
          setStatus("audition ready");
        } catch (err) {
          setStatus(`audition failed: ${err.message}`);
        } finally {
          els.wsAuditionBtn.disabled = false;
        }
      });
    }

    if (els.wsVoicePreviewBtn && els.wsAuditionAudio) {
      els.wsVoicePreviewBtn.addEventListener("click", async () => {
        if (!selectedChar) return;
        const instruct = (els.wsTtsInstruct?.value || "").trim();
        if (!instruct) {
          setStatus("enter a TTS Voice Style / Emotion (instruct) first");
          return;
        }
        els.wsVoicePreviewBtn.disabled = true;
        setStatus("previewing VoiceDesign...");
        try {
          const blob = await designCharacterVoice(selectedChar.id, {
            instruct,
            sample_text: (els.wsGreeting?.value || "").trim(),
            lock_to_base: false,
          });
          if (auditionObjectUrl) URL.revokeObjectURL(auditionObjectUrl);
          auditionObjectUrl = URL.createObjectURL(blob);
          els.wsAuditionAudio.src = auditionObjectUrl;
          els.wsAuditionAudio.classList.remove("hidden");
          await els.wsAuditionAudio.play().catch(() => {});
          setStatus("VoiceDesign preview ready");
        } catch (err) {
          setStatus(`voice preview failed: ${err.message}`);
        } finally {
          els.wsVoicePreviewBtn.disabled = false;
        }
      });
    }

    if (els.wsVoiceDesignBtn && els.wsAuditionAudio) {
      els.wsVoiceDesignBtn.addEventListener("click", async () => {
        if (!selectedChar) return;
        const instruct = (els.wsTtsInstruct?.value || "").trim();
        if (!instruct) {
          setStatus("enter a TTS Voice Style / Emotion (instruct) first");
          return;
        }
        els.wsVoiceDesignBtn.disabled = true;
        setStatus("designing & locking Base voice...");
        try {
          const updated = await designCharacterVoice(selectedChar.id, {
            instruct,
            sample_text: (els.wsGreeting?.value || "").trim(),
            lock_to_base: true,
            row_version: selectedChar.row_version,
          });
          if (updated.wav_url) {
            els.wsAuditionAudio.src = updated.wav_url;
            els.wsAuditionAudio.classList.remove("hidden");
            await els.wsAuditionAudio.play().catch(() => {});
          }
          logEvent(
            `Locked VoiceDesign -> ${updated.active_version?.voice_id} (${updated.registered_model || "Base"})`
          );
          await refreshCatalog(updated.id);
        } catch (err) {
          setStatus(`voice-design failed: ${err.message}`);
        } finally {
          els.wsVoiceDesignBtn.disabled = false;
        }
      });
    }

    els.wsNewBtn.addEventListener("click", async () => {
      const name = prompt("New character name:", "Captain Ember");
      if (!name || !name.trim()) return;
      try {
        const created = await createCharacter({
          name: name.trim(),
          tagline: "Freshly forged in Workshop",
          system_prompt: `You are ${name.trim()} on a live video call. Keep replies to 1-3 short spoken sentences with zero markdown or asterisks.`,
          badge: `${name.trim().toUpperCase().slice(0, 14)} · LIVE`,
        });
        logEvent(`Created character ${created.display_name}`);
        await refreshCatalog(created.id);
      } catch (err) {
        setStatus(`create failed: ${err.message}`);
      }
    });

    els.wsSaveBtn.addEventListener("click", async () => {
      if (!selectedChar) return;
      setStatus("saving...");
      try {
        const payload = {
          row_version: selectedChar.row_version,
          name: els.wsName.value.trim(),
          tagline: els.wsTagline.value.trim(),
          greeting: els.wsGreeting.value.trim(),
          badge: els.wsBadge.value.trim(),
          system_prompt: els.wsSystemPrompt.value,
          voice_id: els.wsVoiceId.value.trim() || "default",
          tts_instruct: els.wsTtsInstruct.value.trim(),
          speech_speed: parseFloat(els.wsSpeed.value) || 1.0,
          speech_pitch_semitones: els.wsPitch ? (parseFloat(els.wsPitch.value) || 0.0) : 0.0,
          voice_fx_preset: els.wsVoiceFx ? els.wsVoiceFx.value : "none",
          change_note: "Workshop save",
        };
        if (els.wsVoiceMode && els.wsVoiceMode.value) {
          payload.voice_mode = els.wsVoiceMode.value;
        }
        if (pendingPortraitB64) payload.portrait_b64 = pendingPortraitB64;
        if (pendingPortraitSha) payload.primary_portrait_sha256 = pendingPortraitSha;
        if (pendingFullFrameSha) payload.full_frame_sha256 = pendingFullFrameSha;
        if (pendingPortraitCrop) payload.portrait_crop = pendingPortraitCrop;
        if (pendingVoiceRefSha) {
          payload.voice_ref_sha256 = pendingVoiceRefSha;
          payload.voice_ref_text = pendingVoiceTranscript;
        }
        const updated = await patchCharacter(selectedChar.id, payload);
        pendingPortraitB64 = null;
        pendingPortraitSha = null;
        pendingFullFrameSha = null;
        pendingPortraitCrop = null;
        pendingVoiceRefSha = null;
        pendingVoiceTranscript = "";
        logEvent(`Saved ${updated.display_name} v${updated.active_version?.version_num}`);
        await refreshCatalog(updated.id);
      } catch (err) {
        setStatus(`save failed: ${err.message}`);
      }
    });

    els.wsExportBtn.addEventListener("click", async () => {
      if (!selectedChar) return;
      try {
        const res = await exportCharacterBundle(selectedChar.id);
        setStatus(`exported -> ${res.exported_dir}`);
        logEvent(`Exported ${selectedChar.display_name} bundle to ${res.exported_dir}`);
      } catch (err) {
        setStatus(`export failed: ${err.message}`);
      }
    });

    if (els.wsDeleteBtn) {
      els.wsDeleteBtn.addEventListener("click", async () => {
        if (!selectedChar || selectedChar.is_builtin) return;
        const label =
          (selectedChar.active_version && selectedChar.active_version.name) ||
          selectedChar.display_name ||
          selectedChar.slug;
        if (!window.confirm(`Delete character "${label}"? This removes it from your cast library.`)) {
          return;
        }
        els.wsDeleteBtn.disabled = true;
        setStatus("deleting...");
        try {
          await archiveCharacter(selectedChar.id, selectedChar.row_version);
          selectedChar = null;
          logEvent(`Deleted character ${label}`);
          await refreshCatalog();
          setStatus("deleted");
        } catch (err) {
          setStatus(`delete failed: ${err.message}`);
        } finally {
          els.wsDeleteBtn.disabled = false;
        }
      });
    }

    if (els.wsMemoryAddBtn && els.wsMemoryInput) {
      els.wsMemoryAddBtn.addEventListener("click", async () => {
        if (!selectedChar) return;
        const fact = els.wsMemoryInput.value.trim();
        if (!fact) return;
        const pid = typeof getProfileId === "function" ? getProfileId() : "family";
        try {
          await createCharacterMemory(selectedChar.id, { fact_text: fact, profile_id: pid });
          els.wsMemoryInput.value = "";
          await loadMemories(selectedChar.id);
          logEvent(`Added caller memory for ${selectedChar.display_name}`);
        } catch (err) {
          setStatus(`memory error: ${err.message}`);
        }
      });
    }

    if (els.wsDreamBtn) {
      els.wsDreamBtn.addEventListener("click", async () => {
        if (!selectedChar) return;
        const pid = typeof getProfileId === "function" ? getProfileId() : "family";
        els.wsDreamBtn.disabled = true;
        setStatus("dreaming memories from recent turns...");
        try {
          const res = await dreamCharacterMemories(selectedChar.id, pid);
          await loadMemories(selectedChar.id);
          if (res.skipped) {
            setStatus(`dream skipped (${res.reason || "idle"})`);
          } else if (res.deferred) {
            setStatus("dream deferred (heylook busy); retry when idle");
          } else {
            const addedCount = Array.isArray(res.added) ? res.added.length : 0;
            const summary = `dreamed +${addedCount} memories (scanned ${res.turns_scanned || 0} turns)`;
            setStatus(summary);
            logEvent(`${selectedChar.display_name}: ${summary}`);
          }
        } catch (err) {
          setStatus(`dream error: ${err.message}`);
        } finally {
          els.wsDreamBtn.disabled = false;
        }
      });
    }

    els.wsCallNowBtn.addEventListener("click", () => {
      if (!selectedChar) return;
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
