import { describe, expect, test } from "bun:test";
import { createXrayController } from "../../web/js/xray.js";

function makeMetricsXray({ includeSamplers = true } = {}) {
  const mkEl = (text = "--") => ({
    textContent: text,
    title: "",
    style: { width: "0%" },
  });
  const els = {
    barStt: mkEl(""),
    valStt: mkEl(),
    barTtft: mkEl(""),
    valTtft: mkEl(),
    barTts: mkEl(""),
    valTts: mkEl(),
    barE2e: mkEl(""),
    valE2e: mkEl(),
    chipTps: mkEl(),
    chipCache: mkEl(),
    chipVisionTier: mkEl(),
    chipRenderMs: mkEl(),
    chipVram: mkEl(),
    ...(includeSamplers ? { chipSamplers: mkEl() } : {}),
  };
  const ctrl = createXrayController({ els, sendJson: () => {} });
  return { ctrl, els };
}

describe("xray performance.sampling receipt", () => {
  test("null-checks missing heylook_perf and missing sampling", () => {
    const { ctrl, els } = makeMetricsXray();
    ctrl.updateMetrics({ llm_tok_per_sec: 42 });
    expect(els.chipSamplers.textContent).toBe("--");
    expect(els.chipSamplers.title).toBe("");

    ctrl.updateMetrics({ heylook_perf: null });
    expect(els.chipSamplers.textContent).toBe("--");

    ctrl.updateMetrics({ heylook_perf: { generation_tps: 55, sampling: null } });
    expect(els.chipSamplers.textContent).toBe("--");
    expect(els.chipSamplers.title).toBe("");
  });

  test("formats values, cascade sources, and dropped list when present", () => {
    const { ctrl, els } = makeMetricsXray();
    ctrl.updateMetrics({
      llm_tok_per_sec: 70.1,
      heylook_perf: {
        sampling: {
          values: {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 0,
            min_p: 0.05,
            presence_penalty: 0.2,
          },
          sources: {
            temperature: "request",
            top_p: "model",
            top_k: "default",
            min_p: "vendor",
            presence_penalty: "model",
          },
          dropped: ["seed"],
        },
      },
    });
    expect(els.chipSamplers.textContent).toBe(
      "t=0.7 p=0.9 k=0 min_p=0.05 pp=0.2 · !1 dropped"
    );
    expect(els.chipSamplers.title).toContain("temperature=0.7 (request)");
    expect(els.chipSamplers.title).toContain("top_p=0.9 (model)");
    expect(els.chipSamplers.title).toContain("dropped: seed");
  });

  test("handles object-shaped dropped map and missing chipSamplers element", () => {
    const { ctrl, els } = makeMetricsXray();
    ctrl.updateMetrics({
      heylook_perf: {
        sampling: {
          values: { temperature: 1.0 },
          sources: { temperature: "default" },
          dropped: { loop_contrast: "unsupported" },
        },
      },
    });
    expect(els.chipSamplers.textContent).toBe("t=1 · !1 dropped");
    expect(els.chipSamplers.title).toBe(
      "temperature=1 (default) · dropped: loop_contrast=unsupported"
    );

    const noSamplers = makeMetricsXray({ includeSamplers: false });
    expect(() =>
      noSamplers.ctrl.updateMetrics({
        heylook_perf: { sampling: { values: { temperature: 0.8 }, sources: {} } },
      })
    ).not.toThrow();
  });

  test("formats v2.0.459+ {key, source, reason} objects in dropped array without [object Object]", () => {
    const { ctrl, els } = makeMetricsXray();
    ctrl.updateMetrics({
      heylook_perf: {
        sampling: {
          values: { temperature: 0.7, top_p: 0.95 },
          sources: { temperature: "model", top_p: "vendor" },
          dropped: [
            { key: "thinking_budget_tokens", source: "model", reason: "thinking_disabled" },
            { key: "reasoning_effort", source: "model", reason: "unsupported_depth" },
          ],
        },
      },
    });
    expect(els.chipSamplers.textContent).toBe("t=0.7 p=0.95 · !2 dropped");
    expect(els.chipSamplers.title).toBe(
      "temperature=0.7 (model) · top_p=0.95 (vendor) · dropped: thinking_budget_tokens (model: thinking_disabled), reasoning_effort (model: unsupported_depth)"
    );
    expect(els.chipSamplers.title).not.toContain("[object Object]");
  });
});
