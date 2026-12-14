/**
 * Format a compact, transparent 1-line ingest receipt for voice clone uploads and saved clones
 * so trim windows and active-speech normalization are never silent.
 */
export function formatVoiceIngestReceipt(voiceClip, filename = "") {
  if (!voiceClip || typeof voiceClip !== "object") return filename ? `from ${filename}` : "";
  const dur = Number(voiceClip.duration_s);
  const srcDur = Number(voiceClip.source_duration_s);
  const parts = [];
  if (Number.isFinite(dur) && dur > 0) {
    if (Number.isFinite(srcDur) && srcDur > dur + 0.25) {
      parts.push(`kept ${dur.toFixed(1)} s of ${srcDur.toFixed(1)} s`);
    } else {
      parts.push(`${dur.toFixed(1)} s`);
    }
  }
  const gainDb = Number(voiceClip.gain_db);
  if (voiceClip.normalized && Number.isFinite(gainDb) && Math.abs(gainDb) >= 0.2) {
    const sign = gainDb >= 0 ? "+" : "";
    const quietHint = gainDb > 12.0 ? " (quiet source — re-record closer if noisy)" : "";
    parts.push(`gain ${sign}${gainDb.toFixed(1)} dB${quietHint}`);
  } else if (voiceClip.normalized === false) {
    parts.push("level unchanged");
  }
  if (filename) parts.push(`from ${filename}`);
  return parts.join(" · ");
}
