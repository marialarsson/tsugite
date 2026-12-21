import { buildLineGeometry } from "./outlineGeometry.js";
import type { JointParams } from "./types.js";

export interface GalleryThumbnail {
  /** SVG viewBox: "minX minY width height" */
  viewBox: string;
  /** Outline polylines as SVG path `d` strings (closed joint wireframe). */
  paths: string[];
}

/**
 * Isometric 2D wireframe of a joint for gallery cells (Tsugite gallery look).
 * Uses closed-joint line geometry — no feedback overlays.
 */
export function buildGalleryThumbnail(params: JointParams): GalleryThumbnail {
  const lines = buildLineGeometry(params, 0);
  const pts = pairsToProjected(lines.outlines);
  if (pts.length === 0) {
    return { viewBox: "0 0 1 1", paths: [] };
  }

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const [a, b] of pts) {
    for (const p of [a, b]) {
      minX = Math.min(minX, p[0]);
      minY = Math.min(minY, p[1]);
      maxX = Math.max(maxX, p[0]);
      maxY = Math.max(maxY, p[1]);
    }
  }
  const pad = Math.max(0.35, 0.06 * Math.max(maxX - minX, maxY - minY, 1));
  minX -= pad;
  minY -= pad;
  maxX += pad;
  maxY += pad;

  // Flip Y for SVG (Y grows down)
  const flip = (y: number) => maxY - (y - minY);
  const paths = pts.map(([a, b]) => {
    const y0 = flip(a[1]);
    const y1 = flip(b[1]);
    return `M ${fmt(a[0])} ${fmt(y0)} L ${fmt(b[0])} ${fmt(y1)}`;
  });

  return {
    viewBox: `${fmt(minX)} ${fmt(minY)} ${fmt(maxX - minX)} ${fmt(maxY - minY)}`,
    paths,
  };
}

/** Classic CAD isometric: X right, Y up, Z depth. */
export function projectIsometric(x: number, y: number, z: number): [number, number] {
  const sx = (x - z) * Math.SQRT1_2;
  const sy = y * 0.9 + (x + z) * 0.35;
  return [sx, sy];
}

function pairsToProjected(
  flat: Float32Array,
): Array<[[number, number], [number, number]]> {
  const out: Array<[[number, number], [number, number]]> = [];
  for (let i = 0; i + 5 < flat.length; i += 6) {
    const a = projectIsometric(flat[i], flat[i + 1], flat[i + 2]);
    const b = projectIsometric(flat[i + 3], flat[i + 4], flat[i + 5]);
    // Drop degenerate segments
    if (Math.hypot(a[0] - b[0], a[1] - b[1]) < 1e-6) continue;
    out.push([a, b]);
  }
  return out;
}

function fmt(n: number): string {
  return (Math.round(n * 1000) / 1000).toString();
}
