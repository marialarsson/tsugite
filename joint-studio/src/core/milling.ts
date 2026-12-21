import type { Axis, JointParams } from "./types.js";
import { evaluateJoint } from "./evaluate.js";
import { insertAxis, matFromFields } from "./voxels.js";

export type MillPass = "rough" | "finish";

export interface MillVertex {
  x: number;
  y: number;
  z: number;
  rapid: boolean;
  arc?: { i: number; j: number; clockwise: boolean };
  /** Rough clears stock; finish is the outline pass. */
  pass?: MillPass;
}

export interface TimberToolpath {
  timberIndex: number;
  label: string;
  vertices: MillVertex[];
}

const LABELS = ["A", "B", "C", "D", "E", "F"];

/**
 * Per-timber toolpaths: complementary pockets with outer-corner rounding
 * for assemblability (Tsugite milling_path arc corners).
 *
 * Arc policy (match legacy planner, do not port it): emit G2/G3 (or ShopBot CG)
 * only on the finish outline when `fab.arcInterpolation` is on and a cut cell’s
 * outer corner sits against kept timber — the same quarter-circle case Tsugite
 * used for assemblability. Roughing lanes stay linear (G1 / M3). Height-field
 * edges that are not those outer-corner arcs stay linear segments.
 *
 * Order per timber / depth layer: roughing clears stock down to the height
 * field (lane passes through cut cells), then the existing finish outline
 * traces the pocket surface.
 */
export function generateToolpaths(params: JointParams): TimberToolpath[] {
  const mat = matFromFields(params.heightFields, params.slidingAxis);
  const evaluation = evaluateJoint(params);
  const dim = params.resolution;
  const voxelMm = Math.min(...params.timberDimsMm) / dim;
  const bitR = params.fab.bitDiameterMm / 2;
  if (params.fab.bitDiameterMm > voxelMm + 1e-6) {
    return [];
  }

  const inset = Math.min(bitR, voxelMm * 0.45);
  const half = voxelMm / 2 - inset;
  if (half <= 0.05) return [];

  const stepDepth = Math.min(params.fab.incremental ? 1.5 : voxelMm, voxelMm);
  const paths: TimberToolpath[] = [];
  const arcSegs = params.fab.arcInterpolation ? 6 : 0;

  for (let n = 0; n < params.timberCount; n++) {
    const fdir = evaluation.fabDirections[n] ?? 1;
    const verts: MillVertex[] = [];
    const safeZ = Math.max(voxelMm, params.fab.bitDiameterMm);

    for (let lay = 0; lay < dim; lay++) {
      const k = fdir === 0 ? lay : dim - 1 - lay;
      const layerDepth = -((lay + 1) * voxelMm);
      const passes = params.fab.incremental
        ? Math.max(1, Math.ceil(voxelMm / stepDepth))
        : 1;

      const cutCells: Array<{ i: number; j: number; cx: number; cy: number }> = [];
      for (let i = 0; i < dim; i++) {
        for (let j = 0; j < dim; j++) {
          const ind = insertAxis([i, j], params.slidingAxis, k);
          if (mat[ind[0]][ind[1]][ind[2]] === n) continue;
          const cx = (i - dim / 2 + 0.5) * voxelMm;
          const cy = (j - dim / 2 + 0.5) * voxelMm;
          cutCells.push({ i, j, cx, cy });
        }
      }
      if (cutCells.length === 0) continue;

      // --- Roughing: clear stock to the height-field depth before finish ---
      for (const cell of cutCells) {
        for (let p = 0; p < passes; p++) {
          const z =
            passes === 1 ? layerDepth : -((lay + (p + 1) / passes) * voxelMm);
          const lane = Math.max(half * 0.55, bitR * 0.35);
          appendRoughClear(verts, cell.cx, cell.cy, lane, z, safeZ);
        }
      }

      // --- Finish outline (existing rounded pocket + center dab) ---
      for (const cell of cutCells) {
        const ind = insertAxis([cell.i, cell.j], params.slidingAxis, k);
        const roundBL = isOuterCorner(mat, n, ind, params.slidingAxis, -1, -1);
        const roundBR = isOuterCorner(mat, n, ind, params.slidingAxis, 1, -1);
        const roundTR = isOuterCorner(mat, n, ind, params.slidingAxis, 1, 1);
        const roundTL = isOuterCorner(mat, n, ind, params.slidingAxis, -1, 1);
        const r = Math.min(bitR * 0.95, half * 0.85);

        for (let p = 0; p < passes; p++) {
          const z =
            passes === 1 ? layerDepth : -((lay + (p + 1) / passes) * voxelMm);

          const outline = roundedSquareOutline(
            cell.cx,
            cell.cy,
            half,
            r,
            [roundBL, roundBR, roundTR, roundTL],
            arcSegs,
          );
          const [x0, y0] = outline[0];
          verts.push({ x: x0, y: y0, z: safeZ, rapid: true, pass: "finish" });
          verts.push({ x: x0, y: y0, z, rapid: false, pass: "finish" });
          for (let s = 1; s < outline.length; s++) {
            const [x, y] = outline[s];
            const prev = outline[s - 1];
            const arc = outline[s][2];
            if (arc && params.fab.arcInterpolation) {
              verts.push({
                x,
                y,
                z,
                rapid: false,
                pass: "finish",
                arc: {
                  i: arc.cx - prev[0],
                  j: arc.cy - prev[1],
                  clockwise: arc.cw,
                },
              });
            } else {
              verts.push({ x, y, z, rapid: false, pass: "finish" });
            }
          }
          verts.push({ x: cell.cx, y: cell.cy, z, rapid: false, pass: "finish" });
          verts.push({ x: x0, y: y0, z, rapid: false, pass: "finish" });
          verts.push({ x: x0, y: y0, z: safeZ, rapid: true, pass: "finish" });
        }
      }
    }

    if (verts.length) {
      verts.push({ x: 0, y: 0, z: safeZ, rapid: true, pass: "finish" });
    }
    paths.push({ timberIndex: n, label: LABELS[n] ?? String(n), vertices: verts });
  }

  void (0 as Axis);
  return paths;
}

/** Zigzag lane clear through one cut cell (linear only). */
function appendRoughClear(
  verts: MillVertex[],
  cx: number,
  cy: number,
  lane: number,
  z: number,
  safeZ: number,
): void {
  const x0 = cx - lane;
  const x1 = cx + lane;
  const y0 = cy - lane;
  const y1 = cy + lane;
  verts.push({ x: x0, y: y0, z: safeZ, rapid: true, pass: "rough" });
  verts.push({ x: x0, y: y0, z, rapid: false, pass: "rough" });
  verts.push({ x: x1, y: y0, z, rapid: false, pass: "rough" });
  verts.push({ x: x1, y: y1, z, rapid: false, pass: "rough" });
  verts.push({ x: x0, y: y1, z, rapid: false, pass: "rough" });
  verts.push({ x: x0, y: y0, z, rapid: false, pass: "rough" });
  verts.push({ x: cx, y: cy, z, rapid: false, pass: "rough" });
  verts.push({ x: cx, y: cy, z: safeZ, rapid: true, pass: "rough" });
}

type Pt = [number, number, { cx: number; cy: number; cw: boolean }?];

/** Square outline BL→BR→TR→TL with optional outer-corner arcs. */
function roundedSquareOutline(
  cx: number,
  cy: number,
  half: number,
  r: number,
  rounds: [boolean, boolean, boolean, boolean],
  arcSegs: number,
): Pt[] {
  const x0 = cx - half;
  const x1 = cx + half;
  const y0 = cy - half;
  const y1 = cy + half;
  const out: Pt[] = [];

  // Start after BL corner along bottom edge
  out.push([rounds[0] ? x0 + r : x0, y0]);

  // Bottom edge → BR
  if (rounds[1] && r > 0.01) {
    out.push([x1 - r, y0]);
    appendArc(out, x1 - r, y0, x1, y0 + r, x1 - r, y0 + r, true, arcSegs);
  } else {
    out.push([x1, y0]);
  }

  // Right edge → TR
  if (rounds[2] && r > 0.01) {
    out.push([x1, y1 - r]);
    appendArc(out, x1, y1 - r, x1 - r, y1, x1 - r, y1 - r, true, arcSegs);
  } else {
    out.push([x1, y1]);
  }

  // Top edge → TL
  if (rounds[3] && r > 0.01) {
    out.push([x0 + r, y1]);
    appendArc(out, x0 + r, y1, x0, y1 - r, x0 + r, y1 - r, true, arcSegs);
  } else {
    out.push([x0, y1]);
  }

  // Left edge → BL
  if (rounds[0] && r > 0.01) {
    out.push([x0, y0 + r]);
    appendArc(out, x0, y0 + r, x0 + r, y0, x0 + r, y0 + r, true, arcSegs);
  } else {
    out.push([x0, y0]);
  }

  return out;
}

function appendArc(
  out: Pt[],
  _x0: number,
  _y0: number,
  x1: number,
  y1: number,
  cx: number,
  cy: number,
  cw: boolean,
  segs: number,
): void {
  if (segs <= 0) {
    out.push([x1, y1, { cx, cy, cw }]);
    return;
  }
  const a0 = Math.atan2(_y0 - cy, _x0 - cx);
  let a1 = Math.atan2(y1 - cy, x1 - cx);
  const r = Math.hypot(_x0 - cx, _y0 - cy);
  // Quarter turn clockwise or ccw
  let delta = a1 - a0;
  if (cw && delta > 0) delta -= Math.PI * 2;
  if (!cw && delta < 0) delta += Math.PI * 2;
  for (let s = 1; s <= segs; s++) {
    const a = a0 + (delta * s) / segs;
    const last = s === segs;
    out.push([
      cx + r * Math.cos(a),
      cy + r * Math.sin(a),
      last ? { cx, cy, cw } : undefined,
    ]);
  }
}

/**
 * Outer corner of a cut cell when the diagonal neighbor is own timber and
 * both adjacent side neighbors are also own (Tsugite region_count≈3 case).
 */
function isOuterCorner(
  mat: number[][][],
  timber: number,
  ind: [number, number, number],
  sax: Axis,
  di: number,
  dj: number,
): boolean {
  const axes = ([0, 1, 2] as Axis[]).filter((a) => a !== sax) as [Axis, Axis];
  const [ax0, ax1] = axes;
  const dim = mat.length;
  const n0 = step(ind, ax0, di, dim);
  const n1 = step(ind, ax1, dj, dim);
  const nd = step(step(ind, ax0, di, dim) ?? ind, ax1, dj, dim);
  if (!n0 || !n1 || !nd) return false;
  const v0 = mat[n0[0]][n0[1]][n0[2]];
  const v1 = mat[n1[0]][n1[1]][n1[2]];
  const vd = mat[nd[0]][nd[1]][nd[2]];
  // Corner between cut cell and kept timber material
  return v0 === timber && v1 === timber && vd === timber;
}

function step(
  ind: [number, number, number],
  ax: Axis,
  d: number,
  dim: number,
): [number, number, number] | null {
  const n: [number, number, number] = [ind[0], ind[1], ind[2]];
  n[ax] += d;
  if (n[ax] < 0 || n[ax] >= dim) return null;
  return n;
}

/** Preview polylines in joint view units (voxel space ~ dim). */
export function toolpathPreviewPositions(
  paths: TimberToolpath[],
  params: JointParams,
): Float32Array[] {
  const voxelMm = Math.min(...params.timberDimsMm) / params.resolution;
  const scale = 1 / voxelMm; // mm → voxel units
  return paths.map((p) => {
    const arr: number[] = [];
    for (const v of p.vertices) {
      arr.push(v.x * scale, v.y * scale, v.z * scale);
    }
    return new Float32Array(arr);
  });
}
