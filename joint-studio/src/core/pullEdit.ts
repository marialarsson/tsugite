import { cellToHeightFace, hoverHighlightQuads, type HfFace } from "./hoverHighlight.js";
import type { Axis, JointParams } from "./types.js";

export interface PullEditSession {
  faces: HfFace[];
  fieldIndex: number;
  faceDir: 0 | 1;
}

/** Resolved height-field edit target from a mesh pick (Tsugite timber + faceDir). */
export interface PullTarget {
  face: HfFace;
  fieldIndex: number;
  faceDir: 0 | 1;
  timberIndex: number;
}

export interface PullPick {
  cell: [number, number, number];
  face: HfFace;
  timber: number;
  faceAx: Axis;
  faceDir: 0 | 1;
}

/**
 * Map a clicked joint cell/face to the correct height-field interface.
 * End timbers have one editable side; middle timbers have two (both interfaces).
 */
export function resolvePullTarget(params: JointParams, pick: PullPick): PullTarget | null {
  const nHf = params.heightFields.length;
  if (nHf === 0) return null;
  const timber = Math.max(0, Math.min(params.timberCount - 1, pick.timber));
  const validDirs = validFaceDirsForTimber(timber, nHf);
  if (!validDirs.length) return null;

  let faceDir: 0 | 1;
  if (pick.faceAx === params.slidingAxis) {
    // Mesh +sax face → Tsugite "top" (faceDir 0); −sax → "bottom" (faceDir 1)
    faceDir = pick.faceDir === 1 ? 0 : 1;
    if (!validDirs.includes(faceDir)) faceDir = validDirs[0];
  } else {
    faceDir = inferFaceDirFromCell(params, pick.cell, timber, validDirs);
  }

  return {
    face: pick.face,
    fieldIndex: timber - faceDir,
    faceDir,
    timberIndex: timber,
  };
}

function validFaceDirsForTimber(timber: number, nHf: number): Array<0 | 1> {
  const out: Array<0 | 1> = [];
  for (const d of [0, 1] as const) {
    const f = timber - d;
    if (f >= 0 && f < nHf) out.push(d);
  }
  return out;
}

function inferFaceDirFromCell(
  params: JointParams,
  cell: [number, number, number],
  timber: number,
  validDirs: Array<0 | 1>,
): 0 | 1 {
  if (validDirs.length === 1) return validDirs[0];
  const sax = params.slidingAxis;
  const [i, j] = cellToHeightFace(cell, sax);
  const k = cell[sax];
  const hLow =
    timber <= 0 ? 0 : (params.heightFields[timber - 1]?.[i]?.[j] ?? 0);
  const hHigh =
    timber >= params.heightFields.length
      ? params.resolution
      : (params.heightFields[timber]?.[i]?.[j] ?? params.resolution);
  const distLow = k - hLow + 0.5;
  const distHigh = hHigh - k - 0.5;
  // Closer to upper interface → faceDir 0; closer to lower → faceDir 1
  const preferred: 0 | 1 = distHigh <= distLow ? 0 : 1;
  return validDirs.includes(preferred) ? preferred : validDirs[0];
}

export interface PullCandidate {
  height: number;
  /** True when this height is the current height-field value for the seed face. */
  current: boolean;
  /** Face quads at this candidate height (Tsugite pull outline). */
  quads: Array<Array<[number, number, number]>>;
  /**
   * Unit voxel boxes for this step — full dashed cubes so both raise and lower
   * directions read clearly (not just a flat face in one direction).
   */
  boxes: Array<Array<[number, number, number]>>;
}

/** Integer heights a face can be set to (0 … resolution inclusive). */
export function reachableHeights(resolution: number): number[] {
  const dim = Math.max(0, Math.round(resolution));
  return Array.from({ length: dim + 1 }, (_, h) => h);
}

/**
 * Ghosts at every reachable height along the sliding axis (both raise and lower).
 * Matches Tsugite Show.selected pull previews: translate the selected face outline
 * by Δheight along sax for each reachable height, and add a unit voxel box so the
 * path reads as dashed voxels in both directions.
 */
export function pullCandidateQuads(
  params: JointParams,
  session: PullEditSession,
  openRatio = 0,
): PullCandidate[] {
  const hf = params.heightFields[session.fieldIndex];
  const seed = session.faces[0];
  if (!hf || !seed) return [];
  const currentH = hf[seed[0]]?.[seed[1]] ?? 0;
  const baseQuads = hoverHighlightQuads(
    params,
    session.faces,
    session.fieldIndex,
    session.faceDir,
    openRatio,
  );
  if (!baseQuads.length) return [];

  const sax = params.slidingAxis;
  const out: PullCandidate[] = [];
  for (const height of reachableHeights(params.resolution)) {
    const delta = height - currentH;
    const quads = baseQuads.map((quad) => translateAlong(quad, sax, delta));
    // hoverHighlightQuads emits [low, high] pairs; extrude each into its timber.
    const boxes = quads.map((quad, qi) =>
      faceToVoxelBox(quad, sax, qi % 2 === 0 ? -1 : 1),
    );
    out.push({ height, current: height === currentH, quads, boxes });
  }
  return out;
}

/** Next height after stepping with ±1, clamped to reachable range. */
export function stepPullHeight(
  current: number,
  delta: -1 | 1,
  resolution: number,
): number {
  return Math.max(0, Math.min(resolution, current + delta));
}

function translateAlong(
  quad: Array<[number, number, number]>,
  sax: Axis,
  delta: number,
): Array<[number, number, number]> {
  if (delta === 0) return quad.map((p) => [...p] as [number, number, number]);
  return quad.map((p) => {
    const q: [number, number, number] = [p[0], p[1], p[2]];
    q[sax] += delta;
    return q;
  });
}

/** Build 8 corners of a unit voxel by extruding a face quad along `sax` by `depth`. */
export function faceToVoxelBox(
  quad: Array<[number, number, number]>,
  sax: Axis,
  depth: number,
): Array<[number, number, number]> {
  if (quad.length < 4) return [];
  const top = quad.slice(0, 4).map((p) => [...p] as [number, number, number]);
  const bot = top.map((p) => {
    const q: [number, number, number] = [p[0], p[1], p[2]];
    q[sax] += depth;
    return q;
  });
  // Corner order: bottom 0..3, top 0..3 (matching face winding)
  return [...bot, ...top];
}

/** 12 edges of an 8-corner box as point pairs. */
export function boxEdges(
  corners: Array<[number, number, number]>,
): Array<[[number, number, number], [number, number, number]]> {
  if (corners.length < 8) return [];
  const [b0, b1, b2, b3, t0, t1, t2, t3] = corners;
  return [
    [b0, b1],
    [b1, b2],
    [b2, b3],
    [b3, b0],
    [t0, t1],
    [t1, t2],
    [t2, t3],
    [t3, t0],
    [b0, t0],
    [b1, t1],
    [b2, t2],
    [b3, t3],
  ];
}
