import { describe, expect, test } from "bun:test";
import {
  describeCloneDeliveryOverrides,
  filterWorkshopDraftForVoiceSource,
  formatVoiceIngestReceipt,
  hasWorkshopFormChanges,
  hasWorkshopTtsOverridesDiff,
  readWorkshopTtsOverrides,
  referenceKindOf,
  resolveWorkshopVoiceCapabilities,
} from "../../web/js/workshop.js";

describe("describeCloneDeliveryOverrides", () => {
  test("returns empty message when delivery is completely neutral", () => {
    const res = describeCloneDeliveryOverrides({
      speed: 1.0,
      pitch: 0.0,
      voiceFx: "none",
      ttsInstruct: "",
      ttsProsody: {},
      dumbMode: false,
      supportsStyle: true,
      supportsProsody: true,
    });
    expect(res.resettable).toEqual([]);
    expect(res.dumbModeActive).toBe(false);
    expect(res.message).toBe("");
  });

  test("flags stacked pitch, speed, FX, style, prosody, and Dumb AI mode on CustomVoice", () => {
    const res = describeCloneDeliveryOverrides({
      speed: 1.15,
      pitch: 2.0,
      voiceFx: "warm",
      ttsInstruct: "Rapid enthusiastic energy",
      ttsProsody: { amused: 0.4 },
      dumbMode: true,
      supportsStyle: true,
      supportsProsody: true,
    });
    expect(res.resettable).toEqual([
      "pitch +2 st (shifts vocal formants)",
      "speed 1.15x",
      "warm effect",
      "speaking style",
      "prosody sliders",
    ]);
    expect(res.dumbModeActive).toBe(true);
    expect(res.message).toContain("pitch +2 st");
    expect(res.message).toContain("Dumb AI mode is also on");
    expect(res.message).toContain("preserving voice identity");
  });

  test("omits style/prosody warnings on Base ICL while still noting Dumb AI cadence layer", () => {
    const res = describeCloneDeliveryOverrides({
      speed: 1.0,
      pitch: 2.0,
      voiceFx: "none",
      ttsInstruct: "Ignored on Base",
      ttsProsody: { warm: 0.5 },
      dumbMode: true,
      supportsStyle: false,
      supportsProsody: false,
    });
    expect(res.resettable).toEqual(["pitch +2 st (shifts vocal formants)"]);
    expect(res.dumbModeActive).toBe(true);
    expect(res.message).not.toContain("speaking style");
    expect(res.message).toContain("Dumb AI mode is also on");
  });

  test("notes voice-preserving Dumb AI cadence alone without offering resettable delivery list", () => {
    const res = describeCloneDeliveryOverrides({
      speed: 1.0,
      pitch: 0.0,
      voiceFx: "none",
      ttsInstruct: "",
      ttsProsody: {},
      dumbMode: true,
      supportsStyle: true,
      supportsProsody: true,
    });
    expect(res.resettable).toEqual([]);
    expect(res.dumbModeActive).toBe(true);
    expect(res.message).toContain("Dumb AI mode is on");
    expect(res.message).toContain("preserving your voice identity");
    expect(res.message).not.toContain("disguise");
  });
});

describe("resolveWorkshopVoiceCapabilities", () => {
  const voiceCatalog = {
    builtin: { available: true, model: "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16", supports_style: true },
    clone: { available: true, model: "Qwen3-TTS-12Hz-1.7B-Base-bf16", supports_style: false },
  };
  const modelsCatalog = {
    tts_models: [
      {
        id: "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
        resident: true,
        supports_prosody: true,
        prosody_axes: ["warm", "amused", "energetic"],
      },
      {
        id: "Qwen3-TTS-12Hz-1.7B-Base-bf16",
        resident: true,
        supports_prosody: false,
        prosody_axes: [],
      },
    ],
  };

  test("enables style, prosody, and mood for built-in speakers on CustomVoice", () => {
    const caps = resolveWorkshopVoiceCapabilities({
      selectedSource: "builtin",
      voiceCatalog,
      modelsCatalog,
    });
    expect(caps.supportsStyle).toBe(true);
    expect(caps.supportsProsody).toBe(true);
    expect(caps.supportsMood).toBe(true);
    expect(caps.prosodyModel?.id).toBe("Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16");
  });

  test("hides prosody sliders and disables dynamic mood for Clone and Design routed to Base ICL", () => {
    for (const source of ["clone", "design"]) {
      const caps = resolveWorkshopVoiceCapabilities({
        selectedSource: source,
        voiceCatalog,
        modelsCatalog,
      });
      expect(caps.supportsStyle).toBe(false);
      expect(caps.supportsProsody).toBe(false);
      expect(caps.supportsMood).toBe(false);
      expect(caps.prosodyModel).toBeNull();
    }
  });

  test("keeps prosody and mood enabled for Clone when routed to CustomVoice", () => {
    const customOnlyCatalog = {
      ...voiceCatalog,
      clone: { available: true, model: "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16", supports_style: true },
    };
    const caps = resolveWorkshopVoiceCapabilities({
      selectedSource: "clone",
      voiceCatalog: customOnlyCatalog,
      modelsCatalog,
    });
    expect(caps.supportsStyle).toBe(true);
    expect(caps.supportsProsody).toBe(true);
    expect(caps.supportsMood).toBe(true);
    expect(caps.prosodyModel?.id).toBe("Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16");
  });
});

describe("filterWorkshopDraftForVoiceSource", () => {
  const sampleDraft = {
    name: "Captain Clueless",
    voice: "eric",
    tts_instruct: "Theatrical booming energy",
    voice_design_description: "Playful mid-range voice",
    speech_speed: 1.15,
    speech_pitch_semitones: 2.0,
    voice_fx_preset: "warm",
    tts_prosody: { amused: 0.5, energetic: 0.4 },
    dynamic_emotion_instruct: true,
    llm_temperature: 0.95,
  };

  test("neutralizes delivery overrides on Rewrite from scratch (draft) for cloned and designed characters", () => {
    for (const source of ["clone", "design"]) {
      const out = filterWorkshopDraftForVoiceSource(sampleDraft, {
        mode: "draft",
        selectedSource: source,
      });
      expect(out.speech_speed).toBe(1.0);
      expect(out.speech_pitch_semitones).toBe(0.0);
      expect(out.voice_fx_preset).toBe("none");
      expect(out.tts_prosody).toEqual({});
      expect(out.tts_instruct).toBeUndefined();
      expect(out.voice).toBeUndefined();
      expect(out.dynamic_emotion_instruct).toBe(true);
      expect(out.voice_design_description).toBe("Playful mid-range voice");
      expect(out.llm_temperature).toBe(0.95);

      const baseOut = filterWorkshopDraftForVoiceSource(sampleDraft, {
        mode: "draft",
        selectedSource: source,
        supportsMood: false,
      });
      expect(baseOut.dynamic_emotion_instruct).toBeUndefined();
    }
  });

  test("preserves drafted delivery overrides for built-in characters and Edit with AI requests", () => {
    const builtinDraft = filterWorkshopDraftForVoiceSource(sampleDraft, {
      mode: "draft",
      selectedSource: "builtin",
    });
    expect(builtinDraft.speech_pitch_semitones).toBe(2.0);
    expect(builtinDraft.tts_instruct).toBe("Theatrical booming energy");
    expect(builtinDraft.dynamic_emotion_instruct).toBe(true);

    const editClone = filterWorkshopDraftForVoiceSource(sampleDraft, {
      mode: "edit",
      selectedSource: "clone",
    });
    expect(editClone.speech_pitch_semitones).toBe(2.0);
    expect(editClone.voice_fx_preset).toBe("warm");
    expect(editClone.dynamic_emotion_instruct).toBe(true);
  });
});

describe("readWorkshopTtsOverrides", () => {
  test("maps blank inputs to null patch keys with empty audition and summary", () => {
    const res = readWorkshopTtsOverrides({
      subtalkerTemperature: "",
      temperature: "   ",
      topK: "",
      seed: "",
    });
    expect(res.patch).toEqual({
      subtalker_temperature: null,
      temperature: null,
      top_k: null,
      seed: null,
    });
    expect(res.audition).toEqual({});
    expect(res.summaryParts).toEqual([]);
  });

  test("parses full valid overrides into patch, audition, and summary", () => {
    const res = readWorkshopTtsOverrides({
      subtalkerTemperature: "0.75",
      temperature: "0.8",
      topK: "40",
      seed: "42",
    });
    expect(res.patch).toEqual({
      subtalker_temperature: 0.75,
      temperature: 0.8,
      top_k: 40,
      seed: 42,
    });
    expect(res.audition).toEqual({
      subtalker_temperature: 0.75,
      temperature: 0.8,
      top_k: 40,
      seed: 42,
    });
    expect(res.summaryParts).toEqual(["subT 0.75", "ttsT 0.8", "k 40", "seed 42"]);
  });

  test("preserves 0.0 greedy subtalker_temperature and only includes set keys in audition", () => {
    const res = readWorkshopTtsOverrides({
      subtalkerTemperature: "0",
      temperature: "",
      topK: "",
      seed: "0",
    });
    expect(res.patch).toEqual({
      subtalker_temperature: 0,
      temperature: null,
      top_k: null,
      seed: 0,
    });
    expect(res.audition).toEqual({ subtalker_temperature: 0, seed: 0 });
    expect(res.summaryParts).toEqual(["subT 0", "seed 0"]);
  });

  test("clamps out-of-range numbers and drops non-numeric inputs", () => {
    const res = readWorkshopTtsOverrides({
      subtalkerTemperature: "-0.5",
      temperature: "9.9",
      topK: "5000",
      seed: "not-a-number",
    });
    expect(res.patch).toEqual({
      subtalker_temperature: 0,
      temperature: 2,
      top_k: 2048,
      seed: null,
    });
    expect(res.audition).toEqual({
      subtalker_temperature: 0,
      temperature: 2,
      top_k: 2048,
    });
  });
});

describe("formatVoiceIngestReceipt", () => {
  test("shows trimmed duration, gain, and quiet-source warning above +12 dB", () => {
    const text = formatVoiceIngestReceipt(
      {
        duration_s: 9.3,
        source_duration_s: 12.5,
        gain_db: 18.5,
        normalized: true,
      },
      "clone.m4a"
    );
    expect(text).toBe(
      "kept 9.3 s of 12.5 s · gain +18.5 dB (quiet source — re-record closer if noisy) · from clone.m4a"
    );
  });

  test("shows clean duration and level unchanged when passthrough without trimming", () => {
    const text = formatVoiceIngestReceipt(
      {
        duration_s: 8.4,
        source_duration_s: 8.5,
        gain_db: 0.0,
        normalized: false,
      },
      "voice.wav"
    );
    expect(text).toBe("8.4 s · level unchanged · from voice.wav");
  });

  test("handles saved blobs that only have duration_s (reopened older clones)", () => {
    expect(formatVoiceIngestReceipt({ duration_s: 9.3 })).toBe("9.3 s");
    expect(formatVoiceIngestReceipt(null)).toBe("");
  });
});

describe("hasWorkshopTtsOverridesDiff & hasWorkshopFormChanges", () => {
  test("detects numeric, 0.0, and cleared TTS sampling overrides cleanly", () => {
    expect(
      hasWorkshopTtsOverridesDiff(
        { subtalker_temperature: 0.0, temperature: 0.9, top_k: 50, seed: 42 },
        { subtalker_temperature: 0, temperature: 0.9, top_k: 50, seed: 42 }
      )
    ).toBe(false);
    expect(
      hasWorkshopTtsOverridesDiff(
        { subtalker_temperature: 0.0 },
        { subtalker_temperature: null, temperature: null, top_k: null, seed: null }
      )
    ).toBe(true);
    expect(
      hasWorkshopTtsOverridesDiff(
        {},
        { subtalker_temperature: 0.0, temperature: null, top_k: null, seed: null }
      )
    ).toBe(true);
  });

  test("detects Studio form edits without input event and returns false when unchanged", () => {
    const savedChar = {
      id: "c-1",
      tags: ["witty", "owl"],
      active_version: {
        name: "Bram",
        tagline: "Night librarian",
        greeting: "Hoo goes there?",
        badge: "OWL · LIVE",
        system_prompt: "You are Bram.",
        appearance_summary: "Brown owl with spectacles.",
        show_own_portrait: true,
        voice_mode: "cloned_voice",
        voice_id: "bram_vd_123456",
        tts_instruct: "Gentle, measured pace.",
        speech_speed: 1.0,
        speech_pitch_semitones: 0.0,
        voice_fx_preset: "none",
        starter_hooks: ["Need a book?"],
        engine_overrides: {
          llm: { temperature: 0.8 },
          tts_prosody: { warm: 0.4 },
          qwen3_tts: { subtalker_temperature: 0.3 },
        },
        extras: {
          dumb_mode: false,
          voice_source: "description",
          voice_design_description: "Deep velvety baritone with Scottish lilt",
          dynamic_emotion_instruct: true,
        },
      },
    };
    const sameForm = {
      name: "Bram",
      tagline: "Night librarian",
      greeting: "Hoo goes there?",
      badge: "OWL · LIVE",
      system_prompt: "You are Bram.",
      dumb_mode: false,
      appearance_summary: "Brown owl with spectacles.",
      show_own_portrait: true,
      voice_design_description: "Deep velvety baritone with Scottish lilt",
      tts_instruct: "Gentle, measured pace.",
      speech_speed: 1.0,
      speech_pitch_semitones: 0.0,
      voice_fx_preset: "none",
      tags: ["witty", "owl"],
      starter_hooks: ["Need a book?"],
      llm_temperature: 0.8,
      dynamic_emotion_instruct: true,
      tts_prosody: { warm: 0.4 },
      tts_overrides: { subtalker_temperature: 0.3, temperature: null, top_k: null, seed: null },
    };
    expect(hasWorkshopFormChanges(savedChar, sameForm)).toBe(false);
    expect(
      hasWorkshopFormChanges(savedChar, {
        ...sameForm,
        voice_design_description: "Crisp tenor with dry amusement",
      })
    ).toBe(true);
    expect(
      hasWorkshopFormChanges(savedChar, {
        ...sameForm,
        tts_instruct: "",
      })
    ).toBe(true);
    expect(
      hasWorkshopFormChanges(savedChar, {
        ...sameForm,
        voice_fx_preset: "warm",
      })
    ).toBe(true);
    expect(
      hasWorkshopFormChanges(savedChar, {
        ...sameForm,
        tts_prosody: { warm: 0.7 },
      })
    ).toBe(true);
    expect(
      hasWorkshopFormChanges(savedChar, {
        ...sameForm,
        tags: ["witty"],
      })
    ).toBe(true);
    expect(
      hasWorkshopFormChanges(savedChar, {
        ...sameForm,
        starter_hooks: ["Need a book?", "Want tea?"],
      })
    ).toBe(true);
  });
});

describe("referenceKindOf", () => {
  test("preserves designed classification after switching to Built-in while keeping clone priority", () => {
    expect(
      referenceKindOf({
        voice_mode: "custom_voice",
        voice_id: "vivian",
        voice_ref_sha256: "abc123",
        voice_design_description: "Warm confident teacher",
      })
    ).toBe("design");

    expect(
      referenceKindOf({
        voice_mode: "cloned_voice",
        voice_id: "captain_123456",
        voice_ref_sha256: "def456",
        voice_design_description: "Drafted caption kept alongside clone",
        extras: { voice_source: "recording" },
      })
    ).toBe("clone");
  });
});
