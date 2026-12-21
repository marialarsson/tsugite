import type { Axis, EvaluationResult, FixedSide, JointParams, MeshData } from "./types.js";
import { applyStabilityTint } from "./analysis/tintMesh.js";
import type { StabilityIssueSeverity } from "./analysis/types.js";
import { OVERLAY_FACE_RGB } from "./overlayPalette.js";
import { timberBodyColor, timberEndColor } from "./types.js";
import { matFromFields } from "./voxels.js";

export interface MeshOptions {
  openRatio?: number;
  evaluation?: EvaluationResult;
  showFeedback?: boolean;
  /** @deprecated g/h are drawn as pattern overlays, not mesh tints */
  showContactTextures?: boolean;
  /** @deprecated g/h are drawn as pattern overlays, not mesh tints */
  showFrictionTextures?: boolean;
  /** How far timber stubs extend beyond the joint cube, in voxel units. */
  stubLength?: number;
  /** Geometric stability tint per timber index (epic 33). */
  stabilityTintByTimber?: ReadonlyMap<number, StabilityIssueSeverity>;
}

const FACE_DEFS: Array<{
  d: [number, number, number];
  corners: Array<[number, number, number]>;
  n: [number, number, number];
  ax: Axis;
  dir: 0 | 1;
}> = [
  { d: [1, 0, 0], n: [1, 0, 0], ax: 0, dir: 1, corners: [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]] },
  { d: [-1, 0, 0], n: [-1, 0, 0], ax: 0, dir: 0, corners: [[0, 0, 1], [0, 1, 1], [0, 1, 0], [0, 0, 0]] },
  { d: [0, 1, 0], n: [0, 1, 0], ax: 1, dir: 1, corners: [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]] },
  { d: [0, -1, 0], n: [0, -1, 0], ax: 1, dir: 0, corners: [[0, 0, 1], [0, 0, 0], [1, 0, 0], [1, 0, 1]] },
  { d: [0, 0, 1], n: [0, 0, 1], ax: 2, dir: 1, corners: [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]] },
  { d: [0, 0, -1], n: [0, 0, -1], ax: 2, dir: 0, corners: [[0, 1, 0], [1, 1, 0], [1, 0, 0], [0, 0, 0]] },
];

/** Joint cube + timber stubs beyond fixed sides; distinct colors; optional weak/strong tint. */
export function buildJointMesh(params: JointParams, options: MeshOptions = {}): MeshData {
  const mat = matFromFields(params.heightFields, params.slidingAxis);
  const dim = params.resolution;
  const openRatio = options.openRatio ?? 0;
  // Tsugite component bases extend ~2.5×component_size beyond the joint cube
  // (Types.create_vertices). component_size ≈ joint width ≈ dim voxel units.
  const stubLen = options.stubLength ?? Math.max(dim * 2.5, 6);
  const positions: number[] = [];
  const normals: number[] = [];
  const colors: number[] = [];
  const indices: number[] = [];

  const origin = -dim / 2;
  // Weak grain (f) may tint the body. Glue/friction (g/h) are pattern overlays
  // only — never solid face colors (those obstruct the joint).
  const weakSet = new Set<string>();
  if (options.showFeedback && options.evaluation) {
    for (let n = 0; n < params.timberCount; n++) {
      for (const v of options.evaluation.breakableVoxels[n] ?? []) {
        weakSet.add(`${n}:${v[0]},${v[1]},${v[2]}`);
      }
    }
  }

  const openOffsets = timberOpenOffsets(params, openRatio);

  // 1) Joint voxel cube
  for (let x = 0; x < dim; x++) {
    for (let y = 0; y < dim; y++) {
      for (let z = 0; z < dim; z++) {
        const owner = mat[x][y][z];
        const isWeak = weakSet.has(`${owner}:${x},${y},${z}`);
        const off = openOffsets[owner] ?? [0, 0, 0];

        for (const face of FACE_DEFS) {
          const nx = x + face.d[0];
          const ny = y + face.d[1];
          const nz = z + face.d[2];
          const outside = nx < 0 || ny < 0 || nz < 0 || nx >= dim || ny >= dim || nz >= dim;
          const neighbor = outside ? -1 : mat[nx][ny][nz];
          if (!outside && neighbor === owner) continue;

          // Per-timber wood tone so mating pieces read; weak overlay still wins.
          let color: [number, number, number] = outside
            ? timberEndColor(owner)
            : timberBodyColor(owner);
          if (isWeak) color = OVERLAY_FACE_RGB.weak;
          color = applyStabilityTint(color, options.stabilityTintByTimber?.get(owner));

          pushQuad(
            positions,
            normals,
            colors,
            indices,
            face.corners.map(([cx, cy, cz]) => [
              origin + (x + cx) + off[0],
              origin + (y + cy) + off[1],
              origin + (z + cz) + off[2],
            ]),
            face.n,
            color,
          );
        }
      }
    }
  }

  // 2) Timber stubs beyond each fixed side (same tone as that timber’s voxels)
  for (let n = 0; n < params.timberCount; n++) {
    const off = openOffsets[n] ?? [0, 0, 0];
    const severity = options.stabilityTintByTimber?.get(n);
    for (const side of params.fixedSides[n] ?? []) {
      addTimberStub(positions, normals, colors, indices, {
        dim,
        origin,
        stubLen,
        side,
        color: applyStabilityTint(timberBodyColor(n), severity),
        endColor: applyStabilityTint(timberEndColor(n), severity),
        openOffset: off,
      });
    }
  }

  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    colors: new Float32Array(colors),
    indices: new Uint32Array(indices),
  };
}

export type OpenOffsetParams = Pick<JointParams, "timberCount" | "resolution" | "slidingAxis">;

/**
 * Separate each timber along the sliding axis when the joint is open.
 * Same rule as the original studio: every piece stays on that one axis, and
 * the ends move opposite ways so the mating faces stay in line.
 */
export function timberOpenOffsets(
  params: OpenOffsetParams,
  openRatio: number,
): Array<[number, number, number]> {
  const noc = params.timberCount;
  if (openRatio <= 0 || noc < 2) {
    return Array.from({ length: noc }, () => [0, 0, 0]);
  }
  return Array.from({ length: noc }, (_, n) => {
    const off: [number, number, number] = [0, 0, 0];
    const signed = (2 * n + 1 - noc) / (noc - 1);
    off[params.slidingAxis] = signed * openRatio * params.resolution * 1.6;
    return off;
  });
}

function addTimberStub(
  positions: number[],
  normals: number[],
  colors: number[],
  indices: number[],
  opts: {
    dim: number;
    origin: number;
    stubLen: number;
    side: FixedSide;
    color: [number, number, number];
    endColor: [number, number, number];
    openOffset: [number, number, number];
  },
): void {
  const { dim, origin, stubLen, side, color, endColor, openOffset } = opts;
  const min: [number, number, number] = [origin, origin, origin];
  const max: [number, number, number] = [origin + dim, origin + dim, origin + dim];

  if (side.dir === 0) {
    min[side.ax] = origin - stubLen;
    max[side.ax] = origin;
  } else {
    min[side.ax] = origin + dim;
    max[side.ax] = origin + dim + stubLen;
  }

  // Slightly inset cross-section so stubs read as bars meeting the cube
  for (let ax = 0 as Axis; ax < 3; ax = (ax + 1) as Axis) {
    if (ax === side.ax) continue;
    min[ax] += 0.02;
    max[ax] -= 0.02;
  }

  const boxFaces: Array<{
    corners: Array<[number, number, number]>;
    n: [number, number, number];
    end: boolean;
  }> = [
    {
      n: [1, 0, 0],
      end: side.ax === 0 && side.dir === 1,
      corners: [
        [max[0], min[1], min[2]],
        [max[0], max[1], min[2]],
        [max[0], max[1], max[2]],
        [max[0], min[1], max[2]],
      ],
    },
    {
      n: [-1, 0, 0],
      end: side.ax === 0 && side.dir === 0,
      corners: [
        [min[0], min[1], max[2]],
        [min[0], max[1], max[2]],
        [min[0], max[1], min[2]],
        [min[0], min[1], min[2]],
      ],
    },
    {
      n: [0, 1, 0],
      end: side.ax === 1 && side.dir === 1,
      corners: [
        [min[0], max[1], min[2]],
        [min[0], max[1], max[2]],
        [max[0], max[1], max[2]],
        [max[0], max[1], min[2]],
      ],
    },
    {
      n: [0, -1, 0],
      end: side.ax === 1 && side.dir === 0,
      corners: [
        [min[0], min[1], max[2]],
        [min[0], min[1], min[2]],
        [max[0], min[1], min[2]],
        [max[0], min[1], max[2]],
      ],
    },
    {
      n: [0, 0, 1],
      end: side.ax === 2 && side.dir === 1,
      corners: [
        [min[0], min[1], max[2]],
        [max[0], min[1], max[2]],
        [max[0], max[1], max[2]],
        [min[0], max[1], max[2]],
      ],
    },
    {
      n: [0, 0, -1],
      end: side.ax === 2 && side.dir === 0,
      corners: [
        [min[0], max[1], min[2]],
        [max[0], max[1], min[2]],
        [max[0], min[1], min[2]],
        [min[0], min[1], min[2]],
      ],
    },
  ];

  for (const face of boxFaces) {
    pushQuad(
      positions,
      normals,
      colors,
      indices,
      face.corners.map(([x, y, z]) => [x + openOffset[0], y + openOffset[1], z + openOffset[2]]),
      face.n,
      face.end ? endColor : color,
    );
  }
}

/** World-space anchor for a timber ID label (outer tip of primary stub). */
export function timberLabelAnchor(
  params: JointParams,
  timberIndex: number,
  openRatio = 0,
): [number, number, number] {
  const dim = params.resolution;
  const origin = -dim / 2;
  const stubLen = Math.max(dim * 2.5, 6);
  const side = params.fixedSides[timberIndex]?.[0];
  const off = timberOpenOffsets(params, openRatio)[timberIndex] ?? [0, 0, 0];
  const mid = origin + dim / 2;
  if (!side) return [mid + off[0], mid + off[1], mid + off[2]];
  const p: [number, number, number] = [mid + off[0], mid + off[1], mid + off[2]];
  const tip = side.dir === 0 ? origin - stubLen : origin + dim + stubLen;
  p[side.ax] = tip + off[side.ax] + (side.dir === 0 ? -0.4 : 0.4);
  return p;
}

function pushQuad(
  positions: number[],
  normals: number[],
  colors: number[],
  indices: number[],
  corners: Array<[number, number, number]>,
  normal: [number, number, number],
  color: [number, number, number],
): void {
  const base = positions.length / 3;
  for (const c of corners) {
    positions.push(c[0], c[1], c[2]);
    normals.push(...normal);
    colors.push(...color);
  }
  indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
}
