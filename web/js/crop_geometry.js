/** Geometry of the hand-framed portrait crop. A box is a square {x, y, side} in source pixels. */

/** Smallest square offered. A picture smaller than this is taken whole. */
export const MIN_SIDE = 64;

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

export function sideLimits(w, h) {
  const max = Math.min(w, h);
  return { min: Math.min(MIN_SIDE, max), max };
}

export function clampBox({ x, y, side }, w, h) {
  const { min, max } = sideLimits(w, h);
  const s = Math.round(clamp(side, min, max));
  return { x: Math.round(clamp(x, 0, w - s)), y: Math.round(clamp(y, 0, h - s)), side: s };
}

export function moveBox(box, dx, dy, w, h) {
  return clampBox({ x: box.x + dx, y: box.y + dy, side: box.side }, w, h);
}

export function centerBoxAt(box, cx, cy, w, h) {
  return clampBox({ x: cx - box.side / 2, y: cy - box.side / 2, side: box.side }, w, h);
}

/** Change the box's size about its own centre. */
export function resizeBox(box, side, w, h) {
  const { min, max } = sideLimits(w, h);
  const s = clamp(side, min, max);
  const cx = box.x + box.side / 2;
  const cy = box.y + box.side / 2;
  return clampBox({ x: cx - s / 2, y: cy - s / 2, side: s }, w, h);
}

/** Zoom 0 is the widest square, 1 the tightest; equal steps scale the view by equal ratios. */
export function sideForZoom(zoom, w, h) {
  const { min, max } = sideLimits(w, h);
  return max * (min / max) ** clamp(zoom, 0, 1);
}

export function zoomForSide(side, w, h) {
  const { min, max } = sideLimits(w, h);
  if (max <= min) return 0;
  return clamp(Math.log(side / max) / Math.log(min / max), 0, 1);
}

/**
 * Where the box starts: the server's suggested crop, rescaled to the picture actually being
 * cut. Without a usable suggestion it is the square the renderer itself would take.
 */
export function startBox(cropMeta, w, h) {
  const box = cropMeta?.crop_box;
  const src = cropMeta?.src_size;
  if (box?.length === 4 && src?.[0] > 0 && src?.[1] > 0) {
    // A suggestion made on a differently shaped picture does not apply to this one.
    if (Math.abs(src[0] / src[1] - w / h) < 0.02) {
      const k = w / src[0];
      const [bx, by, bw, bh] = box.map((v) => v * k);
      const side = Math.min(Math.max(bw, bh), Math.min(w, h));
      return clampBox({ x: bx + bw / 2 - side / 2, y: by + bh / 2 - side / 2, side }, w, h);
    }
  }
  const side = Math.min(w, h);
  return clampBox({ x: (w - side) / 2, y: h > w ? (h - side) * 0.2 : 0, side }, w, h);
}

/** The record saved beside a hand-framed portrait. */
export function cropMeta(box, w, h, outSize) {
  return {
    framing: "manual",
    src_size: [w, h],
    crop_box: [box.x, box.y, box.side, box.side],
    out_size: [outSize, outSize],
  };
}
