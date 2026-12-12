import { describe, expect, test } from "bun:test";
import {
  MIN_SIDE,
  centerBoxAt,
  clampBox,
  cropMeta,
  moveBox,
  resizeBox,
  sideForZoom,
  startBox,
  zoomForSide,
} from "../../web/js/crop_geometry.js";

const inside = (b, w, h) => b.x >= 0 && b.y >= 0 && b.x + b.side <= w && b.y + b.side <= h;

describe("crop geometry", () => {
  test("a box never leaves the picture or goes below the minimum", () => {
    expect(inside(clampBox({ x: -50, y: 9000, side: 5000 }, 1920, 1080), 1920, 1080)).toBe(true);
    expect(clampBox({ x: 0, y: 0, side: 1 }, 1920, 1080).side).toBe(MIN_SIDE);
    expect(clampBox({ x: 0, y: 0, side: 500 }, 40, 30).side).toBe(30);
  });

  test("moving stops at the edges", () => {
    const b = moveBox({ x: 10, y: 10, side: 100 }, -500, 500, 400, 300);
    expect(b).toEqual({ x: 0, y: 200, side: 100 });
  });

  test("centring and resizing keep the chosen point in the middle", () => {
    expect(centerBoxAt({ x: 0, y: 0, side: 100 }, 200, 150, 400, 300)).toEqual({ x: 150, y: 100, side: 100 });
    expect(resizeBox({ x: 150, y: 100, side: 100 }, 200, 400, 300)).toEqual({ x: 100, y: 50, side: 200 });
  });

  test("zoom runs from the widest square to the tightest and back", () => {
    expect(sideForZoom(0, 1920, 1080)).toBeCloseTo(1080);
    expect(sideForZoom(1, 1920, 1080)).toBeCloseTo(MIN_SIDE);
    expect(zoomForSide(sideForZoom(0.4, 1920, 1080), 1920, 1080)).toBeCloseTo(0.4);
    expect(zoomForSide(30, 30, 30)).toBe(0);
  });

  test("the suggestion is rescaled to a downscaled copy of the same picture", () => {
    const meta = { src_size: [4000, 2000], crop_box: [2000, 400, 800, 800] };
    expect(startBox(meta, 2000, 1000)).toEqual({ x: 1000, y: 200, side: 400 });
  });

  test("a non-square suggestion becomes a square about the same centre", () => {
    const meta = { src_size: [1000, 1000], crop_box: [100, 200, 600, 400] };
    expect(startBox(meta, 1000, 1000)).toEqual({ x: 100, y: 100, side: 600 });
  });

  test("a suggestion for a differently shaped picture is ignored", () => {
    const meta = { src_size: [1080, 1920], crop_box: [0, 0, 100, 100] };
    expect(startBox(meta, 1920, 1080)).toEqual({ x: 420, y: 0, side: 1080 });
    expect(startBox(null, 1000, 2000)).toEqual({ x: 0, y: 200, side: 1000 });
  });

  test("the saved record names the square in source pixels", () => {
    expect(cropMeta({ x: 5, y: 6, side: 70 }, 100, 90, 768)).toEqual({
      framing: "manual",
      src_size: [100, 90],
      crop_box: [5, 6, 70, 70],
      out_size: [768, 768],
    });
  });
});
