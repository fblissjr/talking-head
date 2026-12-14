import { getStored } from "./storage.js";

export function profileHeaders() {
  const pid = getStored("profile_id", "family");
  return pid ? { "X-Profile-Id": pid } : {};
}

export function triggerAuthReload() {
  try {
    const last = Number(sessionStorage.getItem("th_auth_reload_ts") || "0");
    const now = Date.now();
    if (now - last > 5000) {
      sessionStorage.setItem("th_auth_reload_ts", String(now));
      window.location.reload();
    }
  } catch {
    window.location.reload();
  }
}

async function reqJson(url, opts = {}) {
  let resp;
  try {
    resp = await fetch(url, {
      ...opts,
      redirect: "manual",
      headers: {
        ...profileHeaders(),
        ...(opts.headers || {}),
      },
    });
  } catch (err) {
    try {
      const probe = await fetch("/api/me", { redirect: "manual", cache: "no-store" });
      if (probe.status === 401 || probe.status === 403 || probe.type === "opaqueredirect") {
        triggerAuthReload();
      }
    } catch {
      // Ignore secondary probe failure and rethrow original error.
    }
    throw err;
  }
  const ctype = resp.headers.get("content-type") || "";
  if (
    resp.type === "opaqueredirect" ||
    resp.status === 401 ||
    (resp.redirected && !ctype.includes("application/json"))
  ) {
    triggerAuthReload();
    throw new Error("Session expired; reloading...");
  }
  if (!resp.ok) {
    const txt = await resp.text().catch(() => "");
    throw new Error(`HTTP ${resp.status}: ${txt.slice(0, 200)}`);
  }
  return resp.json();
}

export function fetchMe() {
  return reqJson("/api/me");
}

export function fetchProfiles() {
  return reqJson("/api/profiles");
}

export function createProfile(displayName, role = "member") {
  return reqJson("/api/profiles", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ display_name: displayName, role }),
  });
}

export function fetchPersonas() {
  return reqJson("/api/personas");
}

export function fetchCharacters() {
  return reqJson("/api/characters");
}

export function fetchCharacter(characterId, { checkPreset = false } = {}) {
  const qs = checkPreset ? "?check_preset=true" : "";
  return reqJson(`/api/characters/${encodeURIComponent(characterId)}${qs}`);
}

export function fetchHeylookPresets() {
  return reqJson("/api/heylook/presets");
}

export function linkCharacterPreset(characterId, payload) {
  return reqJson(`/api/characters/${encodeURIComponent(characterId)}/preset/link`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function createCharacterPreset(characterId, payload) {
  return reqJson(`/api/characters/${encodeURIComponent(characterId)}/preset/create`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function syncCharacterPreset(characterId, payload = {}) {
  return reqJson(`/api/characters/${encodeURIComponent(characterId)}/preset/sync`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function createCharacter(payload) {
  return reqJson("/api/characters", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function patchCharacter(characterId, payload) {
  return reqJson(`/api/characters/${encodeURIComponent(characterId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function archiveCharacter(characterId, rowVersion) {
  return reqJson(
    `/api/characters/${encodeURIComponent(characterId)}?row_version=${encodeURIComponent(rowVersion)}`,
    { method: "DELETE" }
  );
}

export function fetchCharacterVersions(characterId) {
  return reqJson(`/api/characters/${encodeURIComponent(characterId)}/versions`);
}

export function activateCharacterVersion(characterId, versionId, rowVersion) {
  return reqJson(
    `/api/characters/${encodeURIComponent(characterId)}/versions/${encodeURIComponent(versionId)}/activate`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ row_version: rowVersion }),
    }
  );
}

export function deleteCharacterVersion(characterId, versionId) {
  return reqJson(
    `/api/characters/${encodeURIComponent(characterId)}/versions/${encodeURIComponent(versionId)}`,
    { method: "DELETE" }
  );
}

function filenameFromDisposition(resp, fallback) {
  const raw = resp.headers.get("Content-Disposition") || "";
  const m = raw.match(/filename="([^"]+)"/i);
  return m ? m[1] : fallback;
}

export async function downloadCharacterZip(characterId) {
  const resp = await fetch(`/api/characters/${encodeURIComponent(characterId)}/export.zip`, {
    method: "GET",
    redirect: "manual",
    headers: { ...profileHeaders() },
  });
  if (resp.type === "opaqueredirect" || resp.status === 401) {
    triggerAuthReload();
    throw new Error("Session expired; reloading...");
  }
  if (!resp.ok) {
    const txt = await resp.text().catch(() => "");
    throw new Error(`HTTP ${resp.status}: ${txt.slice(0, 200)}`);
  }
  return {
    blob: await resp.blob(),
    filename: filenameFromDisposition(resp, `${characterId}.talking-head.zip`),
  };
}

export async function downloadAllCharactersZip({ includeBuiltins = true, includeMemories = true } = {}) {
  const qs = new URLSearchParams({
    include_builtins: includeBuiltins ? "true" : "false",
    include_memories: includeMemories ? "true" : "false",
  });
  const resp = await fetch(`/api/characters/export-all.zip?${qs.toString()}`, {
    method: "GET",
    redirect: "manual",
    headers: { ...profileHeaders() },
  });
  if (resp.type === "opaqueredirect" || resp.status === 401) {
    triggerAuthReload();
    throw new Error("Session expired; reloading...");
  }
  if (!resp.ok) {
    const txt = await resp.text().catch(() => "");
    throw new Error(`HTTP ${resp.status}: ${txt.slice(0, 200)}`);
  }
  return {
    blob: await resp.blob(),
    filename: filenameFromDisposition(resp, "talking-head-characters.zip"),
  };
}

export async function importCharactersZip(
  file,
  { onConflict = "update", includeMemories = true, dryRun = false } = {}
) {
  const qs = new URLSearchParams({
    on_conflict: onConflict,
    include_memories: includeMemories ? "true" : "false",
  });
  if (dryRun) {
    qs.set("dry_run", "true");
  }
  const resp = await fetch(`/api/characters/import?${qs.toString()}`, {
    method: "POST",
    redirect: "manual",
    headers: {
      ...profileHeaders(),
      "Content-Type": "application/zip",
    },
    body: file,
  });
  const ctype = resp.headers.get("content-type") || "";
  if (resp.type === "opaqueredirect" || resp.status === 401 || (resp.redirected && !ctype.includes("application/json"))) {
    triggerAuthReload();
    throw new Error("Session expired; reloading...");
  }
  if (!resp.ok) {
    const txt = await resp.text().catch(() => "");
    let msg = txt.slice(0, 200);
    try {
      const parsed = JSON.parse(txt);
      if (parsed && parsed.detail) msg = String(parsed.detail);
    } catch (_) {}
    throw new Error(`HTTP ${resp.status}: ${msg}`);
  }
  return resp.json();
}

export function fetchCharacterMemories(characterId, profileId = "family") {
  return reqJson(
    `/api/characters/${encodeURIComponent(characterId)}/memories?profile_id=${encodeURIComponent(profileId)}`
  );
}

export function createCharacterMemory(characterId, payload) {
  return reqJson(`/api/characters/${encodeURIComponent(characterId)}/memories`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function deleteMemory(memoryId) {
  return reqJson(`/api/memories/${encodeURIComponent(memoryId)}`, {
    method: "DELETE",
  });
}

export function fetchSavedSessions({ profileId = "family", characterId = "", limit = 50 } = {}) {
  const qs = new URLSearchParams({ limit: String(limit) });
  if (profileId) qs.set("profile_id", profileId);
  if (characterId) qs.set("character_id", characterId);
  return reqJson(`/api/sessions?${qs.toString()}`);
}

export function deleteSavedSession(sessionId) {
  return reqJson(`/api/sessions/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
  });
}

export function deleteSavedSessions({ profileId = "family", characterId = "" } = {}) {
  const qs = new URLSearchParams();
  if (profileId) qs.set("profile_id", profileId);
  if (characterId) qs.set("character_id", characterId);
  const query = qs.toString();
  return reqJson(`/api/sessions${query ? `?${query}` : ""}`, {
    method: "DELETE",
  });
}

export function dreamCharacterMemories(characterId, profileId = "family") {
  return reqJson(`/api/characters/${encodeURIComponent(characterId)}/dream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ profile_id: profileId }),
  });
}

let _inflightModelsCatalog = null;

export function fetchModelsCatalog() {
  if (!_inflightModelsCatalog) {
    _inflightModelsCatalog = reqJson("/api/models").finally(() => {
      _inflightModelsCatalog = null;
    });
  }
  return _inflightModelsCatalog;
}

export function fetchTelemetryTurns(limit = 30, { q = "", triggerKind = "" } = {}) {
  const qs = new URLSearchParams({ limit: String(limit) });
  if (q && q.trim()) qs.set("q", q.trim());
  if (triggerKind && triggerKind.trim()) qs.set("trigger_kind", triggerKind.trim());
  return reqJson(`/api/telemetry/turns?${qs.toString()}`);
}

export function triggerTune(payload) {
  return reqJson("/api/tune", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function ingestMediaFile(file, { framing = "head_shoulders", transcribe = true } = {}) {
  const qs = new URLSearchParams({
    filename: file.name || "upload.mp4",
    framing,
    transcribe: transcribe ? "true" : "false",
  });
  const resp = await fetch(`/api/ingest/media?${qs.toString()}`, {
    method: "POST",
    redirect: "manual",
    headers: {
      ...profileHeaders(),
      "Content-Type": file.type || "application/octet-stream",
    },
    body: file,
  });
  const ctype = resp.headers.get("content-type") || "";
  if (resp.type === "opaqueredirect" || resp.status === 401 || (resp.redirected && !ctype.includes("application/json"))) {
    triggerAuthReload();
    throw new Error("Session expired; reloading...");
  }
  if (!resp.ok) {
    const txt = await resp.text().catch(() => "");
    throw new Error(`HTTP ${resp.status}: ${txt.slice(0, 200)}`);
  }
  return resp.json();
}

export function registerCharacterVoice(characterId, payload) {
  return reqJson(`/api/characters/${encodeURIComponent(characterId)}/voice`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function designCharacterVoice(characterId, payload) {
  return reqJson(`/api/characters/${encodeURIComponent(characterId)}/voice-design`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...(payload || {}), lock_to_base: true }),
  });
}

export function draftCharacterIdea(payload) {
  return reqJson("/api/workshop/draft", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function startGuidedCharacter(payload) {
  return reqJson("/api/workshop/guided/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function answerGuidedCharacter(sessionId, payload) {
  return reqJson(`/api/workshop/guided/${encodeURIComponent(sessionId)}/answer`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function backGuidedCharacter(sessionId) {
  return reqJson(`/api/workshop/guided/${encodeURIComponent(sessionId)}/back`, {
    method: "POST",
  });
}

export function synthesizeGuidedCharacter(payload) {
  return reqJson("/api/workshop/guided/synthesize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function mirrorCharacterPortrait(characterId, payload = {}) {
  return reqJson(`/api/characters/${encodeURIComponent(characterId)}/mirror`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload || {}),
  });
}

export function fetchSystemPresets() {
  return reqJson("/api/heylook/system-presets");
}

export function reloadSystemPresets() {
  return reqJson("/api/heylook/system-presets/reload", { method: "POST" });
}

export function fetchVoiceCatalog() {
  return reqJson("/api/voices");
}

/**
 * Generate a voice-design sample without changing the character.
 * Resolves to { blob, sampleId }; pass sampleId back to designCharacterVoice with
 * lock_to_base so the server keeps the exact audio that was heard.
 */
export async function previewDesignedVoice(characterId, payload) {
  const resp = await fetch(`/api/characters/${encodeURIComponent(characterId)}/voice-design`, {
    method: "POST",
    redirect: "manual",
    headers: {
      ...profileHeaders(),
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ ...(payload || {}), lock_to_base: false }),
  });
  if (resp.type === "opaqueredirect" || resp.status === 401) {
    triggerAuthReload();
    throw new Error("Session expired; reloading...");
  }
  if (!resp.ok) {
    const txt = await resp.text().catch(() => "");
    throw new Error(`HTTP ${resp.status}: ${txt.slice(0, 200)}`);
  }
  const sampleId = resp.headers.get("X-Voice-Sample-Id") || "";
  return { blob: await resp.blob(), sampleId };
}

export async function auditionCharacterVoice(characterId, payload) {
  const resp = await fetch(`/api/characters/${encodeURIComponent(characterId)}/audition`, {
    method: "POST",
    redirect: "manual",
    headers: {
      ...profileHeaders(),
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload || {}),
  });
  if (resp.type === "opaqueredirect" || resp.status === 401) {
    triggerAuthReload();
    throw new Error("Session expired; reloading...");
  }
  if (!resp.ok) {
    const txt = await resp.text().catch(() => "");
    throw new Error(`HTTP ${resp.status}: ${txt.slice(0, 200)}`);
  }
  return resp.blob();
}

async function reqJsonDetailed(url, opts = {}) {
  const resp = await fetch(url, {
    ...opts,
    redirect: "manual",
    headers: {
      ...profileHeaders(),
      ...(opts.headers || {}),
    },
  });
  const ctype = resp.headers.get("content-type") || "";
  if (
    resp.type === "opaqueredirect" ||
    resp.status === 401 ||
    (resp.redirected && !ctype.includes("application/json"))
  ) {
    triggerAuthReload();
    throw new Error("Session expired; reloading...");
  }
  if (!resp.ok) {
    const txt = await resp.text().catch(() => "");
    let msg = txt.slice(0, 300);
    try {
      const parsed = JSON.parse(txt);
      if (parsed && parsed.detail) msg = String(parsed.detail);
    } catch (_) {}
    throw new Error(`HTTP ${resp.status}: ${msg}`);
  }
  return resp.json();
}

export function fetchAdminSqlSchema() {
  return reqJsonDetailed("/api/admin/sql/schema");
}

export function runAdminSqlQuery({ sql, allowWrites = false, maxRows = 200 }) {
  return reqJsonDetailed("/api/admin/sql/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      sql,
      allow_writes: Boolean(allowWrites),
      max_rows: Number(maxRows || 200),
    }),
  });
}

export function generateAdminSql({ prompt, allowWrites = false }) {
  return reqJsonDetailed("/api/admin/sql/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt,
      allow_writes: Boolean(allowWrites),
    }),
  });
}
