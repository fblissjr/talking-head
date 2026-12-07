/** Procedural zero-asset Web Audio Soundboard routed through masterGainNode. */

export const SOUNDBOARD_ITEMS = [
  { key: "rimshot", label: "Rimshot" },
  { key: "applause", label: "Applause" },
  { key: "fanfare", label: "Fanfare" },
  { key: "crickets", label: "Crickets" },
  { key: "ding", label: "Ding" },
  { key: "boing", label: "Boing" },
];

export function playSfx(key, audioCtrl) {
  const ctx = audioCtrl?.ensureAudioContext?.();
  if (!ctx) return false;
  if (ctx.state === "suspended") ctx.resume().catch(() => {});
  const dest = audioCtrl?.getMasterGainNode?.() || ctx.destination;
  const now = ctx.currentTime;

  const tone = (freq, startOffset, dur, type = "triangle", gainPeak = 0.22, freqEnd = null) => {
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, now + startOffset);
    if (freqEnd != null) {
      osc.frequency.exponentialRampToValueAtTime(Math.max(20, freqEnd), now + startOffset + dur);
    }
    g.gain.setValueAtTime(0.0001, now + startOffset);
    g.gain.exponentialRampToValueAtTime(gainPeak, now + startOffset + 0.015);
    g.gain.exponentialRampToValueAtTime(0.0001, now + startOffset + dur);
    osc.connect(g).connect(dest);
    osc.start(now + startOffset);
    osc.stop(now + startOffset + dur + 0.02);
  };

  const noiseBurst = (startOffset, dur, bandpassHz, q = 1.5, gainPeak = 0.18) => {
    const len = Math.max(1, Math.floor(ctx.sampleRate * dur));
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < len; i += 1) data[i] = Math.random() * 2 - 1;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    const filter = ctx.createBiquadFilter();
    filter.type = "bandpass";
    filter.frequency.value = bandpassHz;
    filter.Q.value = q;
    const g = ctx.createGain();
    g.gain.setValueAtTime(gainPeak, now + startOffset);
    g.gain.exponentialRampToValueAtTime(0.0001, now + startOffset + dur);
    src.connect(filter).connect(g).connect(dest);
    src.start(now + startOffset);
    src.stop(now + startOffset + dur + 0.02);
  };

  switch (key) {
    case "rimshot":
      noiseBurst(0.0, 0.08, 1800, 1.2, 0.24);
      noiseBurst(0.14, 0.08, 1900, 1.2, 0.24);
      noiseBurst(0.28, 0.42, 6500, 0.7, 0.26);
      tone(150, 0.0, 0.09, "sine", 0.2, 95);
      break;
    case "applause":
      for (let i = 0; i < 12; i += 1) {
        noiseBurst(i * 0.07 + Math.random() * 0.03, 0.16, 1200 + Math.random() * 1800, 0.9, 0.11);
      }
      break;
    case "fanfare":
      tone(523.25, 0.0, 0.14, "sawtooth", 0.14);
      tone(659.25, 0.13, 0.14, "sawtooth", 0.14);
      tone(783.99, 0.26, 0.14, "sawtooth", 0.14);
      tone(1046.5, 0.4, 0.42, "triangle", 0.2);
      break;
    case "crickets":
      for (let c = 0; c < 3; c += 1) {
        const base = c * 0.34;
        for (let p = 0; p < 3; p += 1) {
          tone(4300, base + p * 0.055, 0.04, "sine", 0.12);
        }
      }
      break;
    case "ding":
      tone(880, 0.0, 0.45, "sine", 0.24);
      tone(1760, 0.0, 0.3, "sine", 0.09);
      break;
    case "boing":
      tone(160, 0.0, 0.38, "sine", 0.26, 620);
      tone(540, 0.18, 0.24, "sine", 0.12, 290);
      break;
    default:
      tone(520, 0.0, 0.2, "sine", 0.18);
      break;
  }
  return true;
}
