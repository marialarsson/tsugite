/**
 * Build renderable feedback for Tsugite overlays a–h from EvaluationResult.
 * Colors follow ViewSettings / Show.py + overlayPalette (distinct from outlines).
 */
import type { Axis, EvaluationResult, JointParams } from "./types.js";
import { timberOpenOffsets } from "./mesh.js";
import { OVERLAY_COLORS } from "./overlayPalette.js";
import { matFromFields } from "./voxels.js";

export type Vec3 = [number, number, number];

/** ViewSettings.init_unbridge_colors */
export const UNBRIDGE_COLORS: ReadonlyArray<readonly [string, string]> = [
  ["#ff0000", "#00ff00"], // Red / Green
  ["#0000ff", "#ffff00"], // Blue / Yellow
  ["#ff00ff", "#00ffff"], // Magenta / Cyan
  ["#800000", "#008000"], // Dark Red / Dark Green
];

export interface FeedbackOverlays {
  /** a) Unconnected voxels — solid red boxes */
  unconnectedBoxes: Array<{ timber: number; cell: Vec3 }>;
  /** b) Unbridged split — part 0 / part 1 cells for two-tone */
  unbridgedParts: Array<{ timber: number; part: 0 | 1; cells: Vec3[]; color: string }>;
  /** c) Timbers that violate fab direction (whole body orange) */
  unfabTimbers: number[];
  /** c) Orange cells of unfabricatable timbers */
  unfabBoxes: Array<{ timber: number; cell: Vec3 }>;
  /** d) Checkerboard line segments (thick red) — along sliding axis like chess_line_indices */
  checkerLines: Array<[Vec3, Vec3]>;
  /** e) Slide arrows at fixed-side tips (Show.arrows) */
  slideArrows: Array<{
    timber: number;
    ax: Axis;
    dir: 0 | 1;
    origin: Vec3;
    tip: Vec3;
    color: string;
  }>;
  /** e) Timbers with too many slide dirs — red outline */
  tooFreeTimbers: number[];
  /** f) Weak / breakable voxels — yellow */
  weakBoxes: Array<{ timber: number; cell: Vec3 }>;
  /** f) Weak outline polylines */
  weakLines: Array<[Vec3, Vec3]>;
  /** g) Contact quads (optional texture) — empty when contactCounts[n] === -1 */
  contactQuads: Array<{ corners: Vec3[]; timber: number }>;
  /** h) Friction quads (optional texture) */
  frictionQuads: Array<{ corners: Vec3[]; timber: number }>;
}

export function buildFeedbackOverlays(
  params: JointParams,
  evaluation: EvaluationResult,
  openRatio = 0,
  mat?: number[][][],
): FeedbackOverlays {
  const dim = params.resolution;
  const origin = -dim / 2;
  const offs = timberOpenOffsets(params, openRatio);
  const voxelMat = mat ?? matFromFields(params.heightFields, params.slidingAxis);

  const unconnectedBoxes = evaluation.unconnectedVoxels.map((v) => ({
    timber: v.timber,
    cell: offsetCell(v.cell, offs[v.timber], origin),
  }));

  const unbridgedParts = evaluation.unbridgedParts.map((p) => {
    const pair = UNBRIDGE_COLORS[p.timber % UNBRIDGE_COLORS.length];
    return {
      timber: p.timber,
      part: p.part,
      cells: p.cells.map((c) => offsetCell(c, offs[p.timber], origin)),
      color: pair[p.part],
    };
  });

  const unfabTimbers = evaluation.fabDirectionOk
    .map((ok, i) => (ok ? -1 : i))
    .filter((i) => i >= 0);

  const unfabBoxes: Array<{ timber: number; cell: Vec3 }> = [];
  for (const n of unfabTimbers) {
    for (let x = 0; x < dim; x++) {
      for (let y = 0; y < dim; y++) {
        for (let z = 0; z < dim; z++) {
          if (voxelMat[x][y][z] === n) {
            unfabBoxes.push({ timber: n, cell: offsetCell([x, y, z], offs[n], origin) });
          }
        }
      }
    }
  }

  // d) chess_line_indices: line from vert to vert+e_sax (vertex lattice)
  const checkerLines: Array<[Vec3, Vec3]> = [];
  for (const [n, verts] of evaluation.checkerVertices.entries()) {
    for (const v of verts) {
      const start: Vec3 = [
        origin + v[0] + (offs[n]?.[0] ?? 0),
        origin + v[1] + (offs[n]?.[1] ?? 0),
        origin + v[2] + (offs[n]?.[2] ?? 0),
      ];
      const end: Vec3 = [...start];
      end[params.slidingAxis] += 1;
      checkerLines.push([start, end]);
    }
  }

  // e) Show.arrows — place arrows at fixed-side tips; color by interlocks
  const slideArrows: FeedbackOverlays["slideArrows"] = [];
  const tooFreeTimbers = evaluation.interlocks
    .map((ok, i) => (ok ? -1 : i))
    .filter((i) => i >= 0);

  for (let n = 0; n < params.timberCount; n++) {
    const dirs = evaluation.slideDirections[n] ?? [];
    const color = evaluation.interlocks[n] ? OVERLAY_COLORS.slidesOk : OVERLAY_COLORS.tooFree;
    const sides = params.fixedSides[n] ?? [];
    const o = offs[n] ?? [0, 0, 0];
    // Match Show.arrows: ~2.55×component_size beyond joint (stub ≈ 2.5×dim)
    const stub = Math.max(dim * 2.5, 6);
    const d0 = stub + dim * 0.55;
    const d1 = stub * 0.65 + dim * 0.35;
    const d = sides.length === 2 ? d1 : d0;

    for (const [ax, dir] of dirs) {
      // Place one arrow near each fixed side tip, pointing in slide ax/dir
      for (const side of sides.length ? sides : [{ ax, dir }]) {
        const tipSign = side.dir === 0 ? -1 : 1;
        const base: Vec3 = [o[0], o[1], o[2]];
        base[side.ax] = tipSign * d;
        const originV: Vec3 = [...base];
        const tip: Vec3 = [...originV];
        tip[ax] += (dir === 0 ? -1 : 1) * 0.9;
        slideArrows.push({ timber: n, ax, dir, origin: originV, tip, color });
      }
    }
  }

  const weakBoxes = evaluation.breakableVoxels.flatMap((cells, timber) =>
    cells.map((cell) => ({ timber, cell: offsetCell(cell, offs[timber], origin) })),
  );

  const weakLines: Array<[Vec3, Vec3]> = [];
  for (const [n, outline] of (evaluation.breakableOutlines ?? []).entries()) {
    for (let i = 0; i + 1 < outline.length; i += 2) {
      const a = outline[i];
      const b = outline[i + 1];
      weakLines.push([
        [
          origin + a[0] + (offs[n]?.[0] ?? 0),
          origin + a[1] + (offs[n]?.[1] ?? 0),
          origin + a[2] + (offs[n]?.[2] ?? 0),
        ],
        [
          origin + b[0] + (offs[n]?.[0] ?? 0),
          origin + b[1] + (offs[n]?.[1] ?? 0),
          origin + b[2] + (offs[n]?.[2] ?? 0),
        ],
      ]);
    }
  }

  // g/h — only when counts >= 0 (Tsugite: slides empty → -1, no textures)
  const contactQuads =
    evaluation.contactCounts.some((c) => c >= 0)
      ? evaluation.contactFaces.map((f) => ({
          timber: f.timber,
          corners: faceQuad(f.cell, f.ax, f.dir, origin, offs[f.timber] ?? [0, 0, 0]),
        }))
      : [];

  const frictionQuads =
    evaluation.frictionCounts.some((c) => c >= 0)
      ? evaluation.frictionFaces.map((f) => ({
          timber: f.timber,
          corners: faceQuad(f.cell, f.ax, f.dir, origin, offs[f.timber] ?? [0, 0, 0]),
        }))
      : [];

  return {
    unconnectedBoxes,
    unbridgedParts,
    unfabTimbers,
    unfabBoxes,
    checkerLines,
    slideArrows,
    tooFreeTimbers,
    weakBoxes,
    weakLines,
    contactQuads,
    frictionQuads,
  };
}

function offsetCell(
  cell: Vec3,
  off: Vec3 | undefined,
  origin: number,
): Vec3 {
  const o = off ?? [0, 0, 0];
  return [
    origin + cell[0] + 0.5 + o[0],
    origin + cell[1] + 0.5 + o[1],
    origin + cell[2] + 0.5 + o[2],
  ];
}

function faceQuad(
  cell: Vec3,
  ax: Axis,
  dir: 0 | 1,
  origin: number,
  off: Vec3,
): Vec3[] {
  // Clamp cell into joint cube for face rendering when fixed-side loop
  // stores a boundary voxel index.
  const x0 = origin + cell[0] + off[0];
  const y0 = origin + cell[1] + off[1];
  const z0 = origin + cell[2] + off[2];
  const x1 = x0 + 1;
  const y1 = y0 + 1;
  const z1 = z0 + 1;
  if (ax === 0) {
    const x = dir === 0 ? x0 : x1;
    return [
      [x, y0, z0],
      [x, y1, z0],
      [x, y1, z1],
      [x, y0, z1],
    ];
  }
  if (ax === 1) {
    const y = dir === 0 ? y0 : y1;
    return [
      [x0, y, z0],
      [x1, y, z0],
      [x1, y, z1],
      [x0, y, z1],
    ];
  }
  const z = dir === 0 ? z0 : z1;
  return [
    [x0, y0, z],
    [x1, y0, z],
    [x1, y1, z],
    [x0, y1, z],
  ];
}
