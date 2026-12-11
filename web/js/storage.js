const ALLOWLIST = new Set([
  "profile_id",
  "audio_env",
  "mic_device_id",
  "cam_device_id",
  "speaker_device_id",
  "speaker_volume",
  "xray_open",
  "active_view",
  "active_character",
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
