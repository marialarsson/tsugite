import { timberOpenOffsets } from "./mesh.js";
import type { Axis, EvaluationResult, FixedSide, JointParams } from "./types.js";
import { matFromFields } from "./voxels.js";

export interface ArrowMark {
  timber: number;
  /** Shaft start (near timber tip). */
  base: [number, number, number];
  /** Shaft tip / head base. */
  tip: [number, number, number];
  /** True when timber fails interlock (draw red). */
  alert: boolean;
}

/** Tsugite-style line drawing data for the joint studio viewport. */
export interface LineGeometry {
  /** Solid outline segments: flat xyz pairs [a,b, a,b, …]. */
  outlines: Float32Array;
  /** End-face hatch segments (diagonal grain cue). */
  endHatch: Float32Array;
  /** Dashed open-joint connectors (shown when open). */
  openConnectors: Float32Array;
  arrows: ArrowMark[];
}

/**
 * Build voxel silhouettes, stub outlines, open dashed links, and tip arrows.
 * Mirrors setup/Geometries.py joint_line_indices / open_line_indices / arrows.
 */
export function buildLineGeometry(
  params: JointParams,
  openRatio = 0,
  evaluation?: EvaluationResult,
): LineGeometry {
  const mat = matFromFields(params.heightFields, params.slidingAxis);
  const dim = params.resolution;
  const origin = -dim / 2;
  const stubLen = Math.max(dim * 2.5, 6);
  const offsets = timberOpenOffsets(params, openRatio);
  const outlines: number[] = [];
  const endHatch: number[] = [];
  const openConnectors: number[] = [];
  const arrows: ArrowMark[] = [];

  for (let n = 0; n < params.timberCount; n++) {
    const off = offsets[n] ?? [0, 0, 0];
    appendVoxelSilhouette(outlines, mat, dim, origin, n, off, params.fixedSides);
    for (const side of params.fixedSides[n] ?? []) {
      appendStubOutline(outlines, endHatch, dim, origin, stubLen, side, off);
    }
    appendArrow(arrows, params, n, stubLen, origin, off, evaluation);
  }

  if (openRatio > 0.12) {
    appendOpenConnectors(openConnectors, params, stubLen, origin, offsets);
  }

  return {
    outlines: new Float32Array(outlines),
    endHatch: new Float32Array(endHatch),
    openConnectors: new Float32Array(openConnectors),
    arrows,
  };
}

function appendVoxelSilhouette(
  out: number[],
  mat: number[][][],
  dim: number,
  origin: number,
  timber: number,
  off: [number, number, number],
  fixedSides: FixedSide[][],
): void {
  for (let i = 0; i <= dim; i++) {
    for (let j = 0; j <= dim; j++) {
      for (let k = 0; k <= dim; k++) {
        const ind: [number, number, number] = [i, j, k];
        for (let ax = 0 as Axis; ax < 3; ax = (ax + 1) as Axis) {
          if (ind[ax] === dim) continue;
          const { count, values } = lineNeighbors(mat, dim, ind, ax, timber, fixedSides);
          const diagonal = values[0] === values[3] || values[1] === values[2];
          if (count === 1 || count === 3 || (count === 2 && diagonal)) {
            const a = latticePoint(origin, ind, off);
            const bInd: [number, number, number] = [...ind];
            bInd[ax] += 1;
            const b = latticePoint(origin, bInd, off);
            pushSeg(out, a, b);
          }
        }
      }
    }
  }
}

function lineNeighbors(
  mat: number[][][],
  dim: number,
  ind: [number, number, number],
  ax: Axis,
  timber: number,
  fixedSides: FixedSide[][],
): { count: number; values: Array<number | null> } {
  const values: Array<number | null> = [];
  for (let i = -1; i < 1; i++) {
    for (let j = -1; j < 1; j++) {
      const add = [i, j];
      add.splice(ax, 0, 0);
      const ind2: [number, number, number] = [
        ind[0] + add[0],
        ind[1] + add[1],
        ind[2] + add[2],
      ];
      let val: number | null = null;
      if (ind2.every((v) => v >= 0 && v < dim)) {
        val = mat[ind2[0]][ind2[1]][ind2[2]];
      } else {
        for (let n2 = 0; n2 < fixedSides.length; n2++) {
          for (const side of fixedSides[n2] ?? []) {
            const ortho = [ind2[0], ind2[1], ind2[2]].filter((_, a) => a !== side.ax);
            if (ortho.every((v) => v >= 0 && v < dim)) {
              if (ind2[side.ax] < 0 && side.dir === 0) val = n2;
              else if (ind2[side.ax] >= dim && side.dir === 1) val = n2;
            }
          }
        }
      }
      values.push(val);
    }
  }
  return { count: values.filter((v) => v === timber).length, values };
}

function appendStubOutline(
  outlines: number[],
  hatch: number[],
  dim: number,
  origin: number,
  stubLen: number,
  side: FixedSide,
  off: [number, number, number],
): void {
  const { min, max } = stubBounds(dim, origin, stubLen, side);
  const corners = boxCorners(min, max);
  // Outer tip face rectangle + 4 links back to joint face
  const tipFace = faceCorners(min, max, side.ax, side.dir === 1 ? "max" : "min");
  const jointFace = faceCorners(min, max, side.ax, side.dir === 1 ? "min" : "max");
  for (let i = 0; i < 4; i++) {
    pushSeg(outlines, addOff(tipFace[i], off), addOff(tipFace[(i + 1) % 4], off));
    pushSeg(outlines, addOff(tipFace[i], off), addOff(jointFace[i], off));
  }
  // Joint-face rectangle (where stub meets cube)
  for (let i = 0; i < 4; i++) {
    pushSeg(outlines, addOff(jointFace[i], off), addOff(jointFace[(i + 1) % 4], off));
  }
  void corners;

  // Diagonal hatch on tip end-grain (Tsugite cue)
  const [a, b, c, d] = tipFace;
  const steps = 5;
  for (let s = 1; s < steps; s++) {
    const t = s / steps;
    // a--b / d--c edges → hatch toward opposite
    const p0 = lerp3(a, b, t);
    const p1 = lerp3(d, c, t);
    pushSeg(hatch, addOff(p0, off), addOff(p1, off));
  }
}

function appendOpenConnectors(
  out: number[],
  params: JointParams,
  stubLen: number,
  origin: number,
  offsets: Array<[number, number, number]>,
): void {
  const dim = params.resolution;
  for (let n = 0; n < params.timberCount; n++) {
    const off = offsets[n] ?? [0, 0, 0];
    // Link each real stub tip to the matching joint-cube face (gap when open).
    for (const side of params.fixedSides[n] ?? []) {
      const { min, max } = stubBounds(dim, origin, stubLen, side);
      const tipFace = faceCorners(min, max, side.ax, side.dir === 1 ? "max" : "min");
      const jointFace = jointCubeFaceCorners(dim, origin, side.ax, side.dir);
      // Tip follows the open offset; joint face stays put so dashes span the gap.
      for (let i = 0; i < 4; i++) {
        pushSeg(out, addOff(tipFace[i], off), jointFace[i]);
      }
    }
  }
}

function appendArrow(
  arrows: ArrowMark[],
  params: JointParams,
  timber: number,
  stubLen: number,
  origin: number,
  off: [number, number, number],
  evaluation?: EvaluationResult,
): void {
  const side = params.fixedSides[timber]?.[0];
  if (!side) return;
  const dim = params.resolution;
  const mid = origin + dim / 2;
  const tipCoord = side.dir === 0 ? origin - stubLen : origin + dim + stubLen;
  const base: [number, number, number] = [mid + off[0], mid + off[1], mid + off[2]];
  base[side.ax] = tipCoord + off[side.ax];
  const shaft = Math.max(dim * 0.45, 1.2);
  const tip: [number, number, number] = [...base];
  const sign = side.dir === 0 ? -1 : 1;
  tip[side.ax] += sign * shaft;
  const alert = evaluation ? evaluation.interlocks[timber] === false : false;
  arrows.push({ timber, base, tip, alert });
}

function stubBounds(
  dim: number,
  origin: number,
  stubLen: number,
  side: FixedSide,
): { min: [number, number, number]; max: [number, number, number] } {
  const min: [number, number, number] = [origin, origin, origin];
  const max: [number, number, number] = [origin + dim, origin + dim, origin + dim];
  if (side.dir === 0) {
    min[side.ax] = origin - stubLen;
    max[side.ax] = origin;
  } else {
    min[side.ax] = origin + dim;
    max[side.ax] = origin + dim + stubLen;
  }
  return { min, max };
}

function jointCubeFaceCorners(
  dim: number,
  origin: number,
  ax: Axis,
  dir: 0 | 1,
): Array<[number, number, number]> {
  const min: [number, number, number] = [origin, origin, origin];
  const max: [number, number, number] = [origin + dim, origin + dim, origin + dim];
  return faceCorners(min, max, ax, dir === 1 ? "max" : "min");
}

function faceCorners(
  min: [number, number, number],
  max: [number, number, number],
  ax: Axis,
  which: "min" | "max",
): Array<[number, number, number]> {
  const fixed = which === "min" ? min[ax] : max[ax];
  const others = ([0, 1, 2] as Axis[]).filter((a) => a !== ax);
  const u0 = min[others[0]];
  const u1 = max[others[0]];
  const v0 = min[others[1]];
  const v1 = max[others[1]];
  const mk = (u: number, v: number): [number, number, number] => {
    const p: [number, number, number] = [0, 0, 0];
    p[ax] = fixed;
    p[others[0]] = u;
    p[others[1]] = v;
    return p;
  };
  return [mk(u0, v0), mk(u1, v0), mk(u1, v1), mk(u0, v1)];
}

function boxCorners(
  min: [number, number, number],
  max: [number, number, number],
): Array<[number, number, number]> {
  return [
    [min[0], min[1], min[2]],
    [max[0], min[1], min[2]],
    [max[0], max[1], min[2]],
    [min[0], max[1], min[2]],
    [min[0], min[1], max[2]],
    [max[0], min[1], max[2]],
    [max[0], max[1], max[2]],
    [min[0], max[1], max[2]],
  ];
}

function latticePoint(
  origin: number,
  ind: [number, number, number],
  off: [number, number, number],
): [number, number, number] {
  return [origin + ind[0] + off[0], origin + ind[1] + off[1], origin + ind[2] + off[2]];
}

function addOff(
  p: [number, number, number],
  off: [number, number, number],
): [number, number, number] {
  return [p[0] + off[0], p[1] + off[1], p[2] + off[2]];
}

function lerp3(
  a: [number, number, number],
  b: [number, number, number],
  t: number,
): [number, number, number] {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

function pushSeg(
  out: number[],
  a: [number, number, number],
  b: [number, number, number],
): void {
  out.push(a[0], a[1], a[2], b[0], b[1], b[2]);
}
