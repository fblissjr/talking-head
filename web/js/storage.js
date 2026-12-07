const ALLOWLIST = new Set([
  "profile_id",
  "audio_env",
  "xray_open",
  "active_view",
  "debug_log",
]);

const PREFIX = "talking_head.";

export function getStored(key, fallback = null) {
  if (!ALLOWLIST.has(key)) return fallback;
  try {
    const raw = window.localStorage.getItem(PREFIX + key);
    return raw === null ? fallback : raw;
  } catch (_) {
    return fallback;
  }
}

export function setStored(key, value) {
  if (!ALLOWLIST.has(key)) return;
  try {
    if (value == null) {
      window.localStorage.removeItem(PREFIX + key);
    } else {
      window.localStorage.setItem(PREFIX + key, String(value));
    }
  } catch (_) {
    // Ignore storage quota / private-browsing errors
  }
}
