/** Frame a portrait by hand: a square dragged and zoomed over the uncut picture. */

import {
  centerBoxAt,
  cropMeta,
  moveBox,
  resizeBox,
  sideForZoom,
  startBox,
  zoomForSide,
} from "./crop_geometry.js";

const OUT_SIZE = 768; // the size of the server's own portrait crops
const PREVIEW_MAX_EDGE = 1200;

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("That picture could not be opened for framing."));
    img.src = url;
  });
}

/**
 * Show `source` (a File or a URL) with a square starting at `suggestion` (a crop record from
 * the server). Resolves to `{ dataUrl, meta }`, or null when cancelled.
 */
export async function openCropDialog({ source, suggestion = null }) {
  const dialog = document.getElementById("crop-dialog");
  const canvas = document.getElementById("crop-canvas");
  const zoom = document.getElementById("crop-zoom");
  if (!dialog || !canvas || !zoom || dialog.open) return null;

  const objectUrl = typeof source === "string" ? null : URL.createObjectURL(source);
  const listeners = new AbortController();
  try {
    const img = await loadImage(objectUrl || source);
    const w = img.naturalWidth;
    const h = img.naturalHeight;
    const k = Math.min(1, PREVIEW_MAX_EDGE / Math.max(w, h));
    canvas.width = Math.round(w * k);
    canvas.height = Math.round(h * k);
    const ctx = canvas.getContext("2d");
    let box = startBox(suggestion, w, h);
    let drag = null;

    const draw = () => {
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      const [x, y, side] = [box.x * k, box.y * k, box.side * k];
      ctx.beginPath();
      ctx.rect(0, 0, canvas.width, canvas.height);
      ctx.rect(x, y, side, side);
      ctx.fillStyle = "rgba(6, 9, 16, 0.62)";
      ctx.fill("evenodd");
      ctx.strokeStyle = "#6ee7b7";
      ctx.lineWidth = Math.max(2, canvas.width / 320);
      ctx.strokeRect(x, y, side, side);
      zoom.value = String(Math.round(zoomForSide(box.side, w, h) * 1000));
    };
    const update = (next) => {
      box = next;
      draw();
    };
    const pointAt = (e) => {
      const r = canvas.getBoundingClientRect();
      return [((e.clientX - r.left) * w) / r.width, ((e.clientY - r.top) * h) / r.height];
    };
    const on = (target, type, fn, extra = {}) =>
      target.addEventListener(type, fn, { signal: listeners.signal, ...extra });

    on(canvas, "pointerdown", (e) => {
      e.preventDefault();
      canvas.setPointerCapture?.(e.pointerId);
      const [px, py] = pointAt(e);
      const inside = px >= box.x && px <= box.x + box.side && py >= box.y && py <= box.y + box.side;
      // A press outside the square brings the square to the finger.
      if (!inside) update(centerBoxAt(box, px, py, w, h));
      drag = { px, py, from: box };
    });
    on(canvas, "pointermove", (e) => {
      if (!drag) return;
      const [px, py] = pointAt(e);
      update(moveBox(drag.from, px - drag.px, py - drag.py, w, h));
    });
    const release = () => {
      drag = null;
    };
    on(canvas, "pointerup", release);
    on(canvas, "pointercancel", release);
    on(
      canvas,
      "wheel",
      (e) => {
        e.preventDefault();
        update(resizeBox(box, e.deltaY > 0 ? box.side * 1.08 : box.side / 1.08, w, h));
      },
      { passive: false },
    );
    on(canvas, "keydown", (e) => {
      const step = Math.max(1, box.side * (e.shiftKey ? 0.1 : 0.02));
      const moves = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
      if (moves[e.key]) update(moveBox(box, ...moves[e.key], w, h));
      else if (e.key === "+" || e.key === "=") update(resizeBox(box, box.side / 1.08, w, h));
      else if (e.key === "-") update(resizeBox(box, box.side * 1.08, w, h));
      else return;
      e.preventDefault();
    });
    on(zoom, "input", () => update(resizeBox(box, sideForZoom(Number(zoom.value) / 1000, w, h), w, h)));

    const closed = new Promise((resolve) => on(dialog, "close", () => resolve(dialog.returnValue)));
    dialog.returnValue = "";
    dialog.showModal();
    draw();
    canvas.focus({ preventScroll: true });
    if ((await closed) !== "confirm") return null;

    const out = document.createElement("canvas");
    out.width = OUT_SIZE;
    out.height = OUT_SIZE;
    const octx = out.getContext("2d");
    octx.imageSmoothingQuality = "high";
    octx.drawImage(img, box.x, box.y, box.side, box.side, 0, 0, OUT_SIZE, OUT_SIZE);
    return { dataUrl: out.toDataURL("image/jpeg", 0.92), meta: cropMeta(box, w, h, OUT_SIZE) };
  } finally {
    listeners.abort();
    if (objectUrl) URL.revokeObjectURL(objectUrl);
  }
}
