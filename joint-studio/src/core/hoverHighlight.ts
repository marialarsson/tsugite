import { timberOpenOffsets } from "./mesh.js";
import type { Axis, JointParams } from "./types.js";
import { matFromFields } from "./voxels.js";

export type HfFace = [number, number];

/** Dark grey used for the hovered push/pull face (Show.selected → 0.2,0.2,0.2). */
export const HOVER_FACE_COLOR = "#333333";

/**
 * World-space quads for height-field faces that would be pushed/pulled.
 * Draws the interface on *both* mating timbers so the counterpart is visible
 * when the joint is open (Tsugite hover cue, both sides).
 */
export function hoverHighlightQuads(
  params: JointParams,
  faces: HfFace[],
  fieldIndex: number,
  faceDir: 0 | 1 = 1,
  openRatio = 0,
): Array<Array<[number, number, number]>> {
  const dim = params.resolution;
  const sax = params.slidingAxis;
  const origin = -dim / 2;
  const hf = params.heightFields[fieldIndex];
  if (!hf?.length || !faces.length) return [];

  // Interface between timber `fieldIndex` (below along +sax) and `fieldIndex+1` (above).
  const timberLow = Math.max(0, Math.min(params.timberCount - 1, fieldIndex));
  const timberHigh = Math.max(0, Math.min(params.timberCount - 1, fieldIndex + 1));
  const sides: Array<{ timber: number; nudge: number }> =
    timberLow === timberHigh
      ? [{ timber: timberLow, nudge: faceDir === 1 ? 0.02 : -0.02 }]
      : [
          { timber: timberLow, nudge: -0.02 },
          { timber: timberHigh, nudge: 0.02 },
        ];

  const offsets = timberOpenOffsets(params, openRatio);
  const axes = ([0, 1, 2] as Axis[]).filter((a) => a !== sax);
  const quads: Array<Array<[number, number, number]>> = [];

  for (const [i, j] of faces) {
    if (i < 0 || j < 0 || i >= dim || j >= dim) continue;
    const h = Math.max(0, Math.min(dim, hf[i]?.[j] ?? 0));
    const u0 = origin + i;
    const u1 = origin + i + 1;
    const v0 = origin + j;
    const v1 = origin + j + 1;
    for (const { timber, nudge } of sides) {
      const off = offsets[timber] ?? [0, 0, 0];
      const s = origin + h + nudge;
      const mk = (u: number, v: number): [number, number, number] => {
        const p: [number, number, number] = [0, 0, 0];
        p[sax] = s + off[sax];
        p[axes[0]] = u + off[axes[0]];
        p[axes[1]] = v + off[axes[1]];
        return p;
      };
      quads.push([mk(u0, v0), mk(u1, v0), mk(u1, v1), mk(u0, v1)]);
    }
  }
  return quads;
}

/** Map a joint-cube voxel cell to height-field indices (orthogonal to sliding axis). */
export function cellToHeightFace(
  cell: [number, number, number],
  slidingAxis: Axis,
): HfFace {
  const axes = ([0, 1, 2] as Axis[]).filter((a) => a !== slidingAxis);
  return [cell[axes[0]], cell[axes[1]]];
}

export interface JointFacePick {
  cell: [number, number, number];
  face: HfFace;
  timber: number;
  faceAx: Axis;
  faceDir: 0 | 1;
}

/**
 * Map a world-space mesh hit (with face normal) back to a joint-cube cell.
 * Accounts for open-joint timber offsets so drag/hover work when separated.
 */
export function pickJointFaceFromWorld(
  params: Pick<
    JointParams,
    "resolution" | "slidingAxis" | "timberCount" | "fixedSides" | "heightFields"
  >,
  point: [number, number, number],
  normal: [number, number, number],
  openRatio = 0,
): JointFacePick | null {
  const dim = params.resolution;
  const origin = -dim / 2;
  const inset = 0.05;
  const px = point[0] - normal[0] * inset;
  const py = point[1] - normal[1] * inset;
  const pz = point[2] - normal[2] * inset;
  const ax = (Math.abs(normal[0]) > 0.7 ? 0 : Math.abs(normal[1]) > 0.7 ? 1 : 2) as Axis;
  const faceDir = (normal[ax] > 0 ? 1 : 0) as 0 | 1;
  const offsets = timberOpenOffsets(params, openRatio);
  const mat =
    "heightFields" in params && params.heightFields?.length
      ? matFromFields(params.heightFields, params.slidingAxis)
      : null;

  // Prefer the timber whose inverse open-offset lands inside the joint cube.
  // When offsets tie (joint closed), use voxel ownership so middle timbers pick correctly.
  let best: JointFacePick | null = null;
  let bestDist = Infinity;
  let bestOwned = false;
  for (let timber = 0; timber < params.timberCount; timber++) {
    const off = offsets[timber] ?? [0, 0, 0];
    const ix = Math.floor(px - off[0] - origin);
    const iy = Math.floor(py - off[1] - origin);
    const iz = Math.floor(pz - off[2] - origin);
    if (ix < 0 || iy < 0 || iz < 0 || ix >= dim || iy >= dim || iz >= dim) continue;
    const cx = origin + ix + 0.5 + off[0];
    const cy = origin + iy + 0.5 + off[1];
    const cz = origin + iz + 0.5 + off[2];
    const dist = Math.hypot(point[0] - cx, point[1] - cy, point[2] - cz);
    const owned = mat?.[ix]?.[iy]?.[iz] === timber;
    const better =
      dist < bestDist - 1e-6 ||
      (Math.abs(dist - bestDist) <= 1e-6 && owned && !bestOwned);
    if (!better) continue;
    bestDist = dist;
    bestOwned = owned;
    const cell: [number, number, number] = [ix, iy, iz];
    best = {
      cell,
      face: cellToHeightFace(cell, params.slidingAxis),
      timber,
      faceAx: ax,
      faceDir,
    };
  }
  return best;
}
