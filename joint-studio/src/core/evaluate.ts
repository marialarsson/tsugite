/**
 * Port of setup/Evaluation.py — Evaluation.update and helpers.
 * Control flow and predicates match the original for overlay metrics a–h.
 */
import { getBreakableVoxels } from "./breakable.js";
import type {
  Axis,
  EvaluationResult,
  FaceMark,
  FixedSide,
  JointParams,
} from "./types.js";
import { matFromFields } from "./voxels.js";

type Mat = number[][][];

export function evaluateJoint(params: JointParams): EvaluationResult {
  const mat = matFromFields(params.heightFields, params.slidingAxis);
  return evaluateVoxelMatrix(mat, params);
}

/** Mirrors Evaluation.update(voxel_matrix, type). */
export function evaluateVoxelMatrix(mat: Mat, params: JointParams): EvaluationResult {
  const noc = params.timberCount;
  const sax = params.slidingAxis;
  const dim = params.resolution;
  const fixedSides = params.fixedSides;

  const voxelMatrixWithSides = addFixedSides(mat, fixedSides);

  // Voxel connection (on padded matrix — includes fixed-side pads as material)
  const connected: boolean[] = [];
  for (let n = 0; n < noc; n++) {
    connected.push(isConnected(voxelMatrixWithSides, n));
  }

  // Separate unconnected voxels (a) via is_connected_to_fixed_side on unpadded mat
  const { connectedMat, unconnectedVoxels } = separateUnconnected(mat, fixedSides, dim);

  // Bridging: connectivity of connected-only matrix with sides padded
  const connectedWithSides = addFixedSides(connectedMat, fixedSides);
  const bridged: boolean[] = [];
  const unbridgedParts: EvaluationResult["unbridgedParts"] = [];
  for (let n = 0; n < noc; n++) {
    const ok = isConnected(connectedWithSides, n);
    bridged.push(ok);
    if (!ok && (fixedSides[n]?.length ?? 0) >= 2) {
      const parts = separateUnbridged(mat, fixedSides, dim, n);
      unbridgedParts.push({ timber: n, part: 0, cells: parts[0] });
      unbridgedParts.push({ timber: n, part: 1, cells: parts[1] });
    }
  }

  // Fabricatability by direction constraint
  const fabDirections: number[] = [];
  const fabDirectionOk: boolean[] = [];
  for (let n = 0; n < noc; n++) {
    if (n === 0 || n === noc - 1) {
      fabDirectionOk.push(true);
      fabDirections.push(n === 0 ? 0 : 1);
    } else {
      const { ok, fabDir } = isFabDirectionOk(mat, sax, n);
      fabDirectionOk.push(ok);
      fabDirections.push(fabDir);
    }
  }

  // Chessboard
  const checker: boolean[] = [];
  const checkerVertices: Array<Array<[number, number, number]>> = [];
  for (let n = 0; n < noc; n++) {
    const { hit, verts } = getChessboardVertices(mat, sax, n);
    checker.push(hit);
    checkerVertices.push(verts);
  }

  // Sliding directions
  const { directions: slides, counts: slideCounts } = getSlidingDirections(
    voxelMatrixWithSides,
    noc,
  );
  const slideDirections = slides.map((list) =>
    list.map(([ax, dir]) => [ax, dir as 0 | 1] as [Axis, 0 | 1]),
  );
  const interlocks: boolean[] = [];
  let interlock = true;
  for (let n = 0; n < noc; n++) {
    const ok =
      n === 0 || n === noc - 1 ? slideCounts[n] <= 1 : slideCounts[n] === 0;
    interlocks.push(ok);
    if (!ok) interlock = false;
  }

  // Friction / contact
  const contactFaces: FaceMark[] = [];
  const frictionFaces: FaceMark[] = [];
  const contactCounts: number[] = [];
  const frictionCounts: number[] = [];
  for (let n = 0; n < noc; n++) {
    const areas = getFrictionAndContactAreas(mat, slides[n] ?? [], fixedSides, n);
    contactCounts.push(areas.contact);
    frictionCounts.push(areas.friction);
    contactFaces.push(...areas.contactFaces);
    frictionFaces.push(...areas.frictionFaces);
  }

  // Grain / breakable
  const breakable: boolean[] = [];
  const breakableVoxels: Array<Array<[number, number, number]>> = [];
  const breakableOutlines: Array<Array<[number, number, number]>> = [];
  for (let n = 0; n < noc; n++) {
    const br = getBreakableVoxels(mat, fixedSides[n] ?? [], sax, n);
    breakable.push(br.breakable);
    breakableVoxels.push(br.voxels);
    breakableOutlines.push(br.outlines);
  }

  let valid = true;
  if (!interlock || !connected.every(Boolean) || !bridged.every(Boolean)) {
    valid = false;
  } else if (
    breakable.some(Boolean) ||
    checker.some(Boolean) ||
    !fabDirectionOk.every(Boolean)
  ) {
    valid = false;
  }

  return {
    valid,
    connected,
    bridged,
    interlock,
    interlocks,
    fabDirectionOk,
    fabDirections,
    checker,
    checkerVertices,
    breakable,
    breakableVoxels,
    breakableOutlines,
    slideCounts,
    slideDirections,
    unconnectedVoxels,
    unbridgedParts,
    contactFaces,
    frictionFaces,
    contactCounts,
    frictionCounts,
  };
}

/** Evaluation.seperate_unconnected */
function separateUnconnected(
  voxelMatrix: Mat,
  fixedSides: FixedSide[][],
  dim: number,
): {
  connectedMat: Mat;
  unconnectedVoxels: EvaluationResult["unconnectedVoxels"];
} {
  const connectedMat = emptyMat(dim, -1);
  const unconnectedVoxels: EvaluationResult["unconnectedVoxels"] = [];
  for (let i = 0; i < dim; i++) {
    for (let j = 0; j < dim; j++) {
      for (let k = 0; k < dim; k++) {
        const ind: [number, number, number] = [i, j, k];
        const val = voxelMatrix[i][j][k];
        const connected = isConnectedToFixedSide([ind], voxelMatrix, fixedSides[val] ?? []);
        if (connected) {
          connectedMat[i][j][k] = val;
        } else {
          unconnectedVoxels.push({ timber: val, cell: ind });
        }
      }
    }
  }
  return { connectedMat, unconnectedVoxels };
}

/** Evaluation.seperate_unbridged → cell lists for parts 0 and 1 */
function separateUnbridged(
  voxelMatrix: Mat,
  fixedSides: FixedSide[][],
  dim: number,
  n: number,
): [Array<[number, number, number]>, Array<[number, number, number]>] {
  const part0: Array<[number, number, number]> = [];
  const part1: Array<[number, number, number]> = [];
  const sides = fixedSides[n] ?? [];
  for (let i = 0; i < dim; i++) {
    for (let j = 0; j < dim; j++) {
      for (let k = 0; k < dim; k++) {
        if (voxelMatrix[i][j][k] !== n) continue;
        const ind: [number, number, number] = [i, j, k];
        if (isConnectedToFixedSide([ind], voxelMatrix, [sides[0]])) part0.push(ind);
        if (isConnectedToFixedSide([ind], voxelMatrix, [sides[1]])) part1.push(ind);
      }
    }
  }
  return [part0, part1];
}

/** Evaluation.get_friction_and_contact_areas */
export function getFrictionAndContactAreas(
  mat: Mat,
  slides: Array<[Axis, number]>,
  fixedSides: FixedSide[][],
  n: number,
): {
  friction: number;
  contact: number;
  frictionFaces: FaceMark[];
  contactFaces: FaceMark[];
} {
  if (slides.length === 0) {
    return { friction: -1, contact: -1, frictionFaces: [], contactFaces: [] };
  }

  let friction = 0;
  let contact = 0;
  const frictionFaces: FaceMark[] = [];
  const contactFaces: FaceMark[] = [];

  const otherFixedSides: FixedSide[] = [];
  for (let n2 = 0; n2 < fixedSides.length; n2++) {
    if (n2 === n) continue;
    otherFixedSides.push(...(fixedSides[n2] ?? []));
  }

  const badAxes = new Set(slides.map(([ax]) => ax));
  const frictionAxes = ([0, 1, 2] as Axis[]).filter((ax) => !badAxes.has(ax));

  const dim = mat.length;
  for (let i = 0; i < dim; i++) {
    for (let j = 0; j < dim; j++) {
      for (let k = 0; k < dim; k++) {
        if (mat[i][j][k] !== n) continue;
        const ind: [number, number, number] = [i, j, k];
        for (let ax = 0 as Axis; ax < 3; ax = (ax + 1) as Axis) {
          for (let dir = 0 as 0 | 1; dir < 2; dir = (dir + 1) as 0 | 1) {
            const nind = [...ind] as [number, number, number];
            nind[ax] += 2 * dir - 1; // -1 or +1
            let cont = false;
            if (nind[ax] < 0) {
              if (fixedSideUnique({ ax, dir: 0 }, otherFixedSides)) cont = true;
            } else if (nind[ax] >= dim) {
              if (fixedSideUnique({ ax, dir: 1 }, otherFixedSides)) cont = true;
            } else if (mat[nind[0]][nind[1]][nind[2]] !== n) {
              cont = true;
            }
            if (cont) {
              contact += 1;
              contactFaces.push({ timber: n, ax, cell: [...ind], dir });
              if (frictionAxes.includes(ax)) {
                friction += 1;
                frictionFaces.push({ timber: n, ax, cell: [...ind], dir });
              }
            }
          }
        }
      }
    }
  }

  // Fixed-side faces of current material
  for (const side of fixedSides[n] ?? []) {
    for (let i = 0; i < dim; i++) {
      for (let j = 0; j < dim; j++) {
        const nind = [i, j] as number[];
        const axind = side.dir * (dim - 1);
        nind.splice(side.ax, 0, axind);
        const ni = nind as [number, number, number];
        if (mat[ni[0]][ni[1]][ni[2]] !== n) {
          contact += 1;
          contactFaces.push({
            timber: n,
            ax: side.ax,
            cell: [...ni],
            dir: side.dir,
          });
          if (frictionAxes.includes(side.ax)) {
            friction += 1;
            frictionFaces.push({
              timber: n,
              ax: side.ax,
              cell: [...ni],
              dir: side.dir,
            });
          }
        }
      }
    }
  }

  return { friction, contact, frictionFaces, contactFaces };
}

/** Misc.FixedSide.unique */
function fixedSideUnique(side: FixedSide, otherSides: FixedSide[]): boolean {
  for (const o of otherSides) {
    if (o.ax === side.ax && o.dir === side.dir) return false;
  }
  return true;
}

/** Evaluation.is_connected_to_fixed_side */
export function isConnectedToFixedSide(
  indices: Array<[number, number, number]>,
  mat: Mat,
  fixedSides: FixedSide[],
): boolean {
  if (indices.length === 0) return false;
  const dim = mat.length;
  const key = (p: [number, number, number]) => `${p[0]},${p[1]},${p[2]}`;
  let current = indices.map((p) => [...p] as [number, number, number]);
  const seen = new Set(current.map(key));

  for (;;) {
    for (const ind of current) {
      for (const side of fixedSides) {
        if (ind[side.ax] === 0 && side.dir === 0) return true;
        if (ind[side.ax] === dim - 1 && side.dir === 1) return true;
      }
    }
    const neighbors = getIndicesOfSameNeighbors(current, mat);
    const next: Array<[number, number, number]> = [];
    for (const n of neighbors) {
      const k = key(n);
      if (!seen.has(k)) {
        seen.add(k);
        next.push(n);
      }
    }
    if (next.length === 0) return false;
    // Only the frontier — re-walking the whole component each hop is O(n²)
    // and made 5×5 × 6-timber suggestion search freeze the studio.
    current = next;
  }
}

function getIndicesOfSameNeighbors(
  indices: Array<[number, number, number]>,
  mat: Mat,
): Array<[number, number, number]> {
  const dim = mat.length;
  if (indices.length === 0) return [];
  const val = mat[indices[0][0]][indices[0][1]][indices[0][2]];
  const found = new Map<string, [number, number, number]>();
  for (const ind of indices) {
    for (let ax = 0; ax < 3; ax++) {
      for (const dir of [-1, 1]) {
        const ind2: [number, number, number] = [ind[0], ind[1], ind[2]];
        ind2[ax] = ind2[ax] + dir;
        if (ind2[ax] < 0 || ind2[ax] >= dim) continue;
        if (mat[ind2[0]][ind2[1]][ind2[2]] === val) {
          found.set(`${ind2[0]},${ind2[1]},${ind2[2]}`, ind2);
        }
      }
    }
  }
  return [...found.values()];
}

export function isConnected(mat: Mat, n: number): boolean {
  const all = collectIndices(mat, n);
  if (all.length === 0) return false;
  const reachable = floodSame(mat, all[0], n);
  return reachable.length === all.length;
}

function collectIndices(mat: Mat, n: number): Array<[number, number, number]> {
  const out: Array<[number, number, number]> = [];
  for (let i = 0; i < mat.length; i++) {
    for (let j = 0; j < mat[i].length; j++) {
      for (let k = 0; k < mat[i][j].length; k++) {
        if (mat[i][j][k] === n) out.push([i, j, k]);
      }
    }
  }
  return out;
}

function floodSame(
  mat: Mat,
  start: [number, number, number],
  n: number,
): Array<[number, number, number]> {
  const key = (p: [number, number, number]) => `${p[0]},${p[1]},${p[2]}`;
  const seen = new Set<string>();
  const stack: Array<[number, number, number]> = [start];
  const out: Array<[number, number, number]> = [];
  while (stack.length) {
    const p = stack.pop()!;
    const k = key(p);
    if (seen.has(k)) continue;
    if (mat[p[0]]?.[p[1]]?.[p[2]] !== n) continue;
    seen.add(k);
    out.push(p);
    const [i, j, kk] = p;
    for (const q of [
      [i + 1, j, kk],
      [i - 1, j, kk],
      [i, j + 1, kk],
      [i, j - 1, kk],
      [i, j, kk + 1],
      [i, j, kk - 1],
    ] as Array<[number, number, number]>) {
      if (!seen.has(key(q))) stack.push(q);
    }
  }
  return out;
}

/** Evaluation.add_fixed_sides */
export function addFixedSides(mat: Mat, fixedSides: FixedSide[][]): Mat {
  const dim = mat.length;
  const padBefore = [0, 0, 0];
  const padAfter = [0, 0, 0];
  const valBefore = [-1, -1, -1];
  const valAfter = [-1, -1, -1];

  for (let n = 0; n < fixedSides.length; n++) {
    for (const side of fixedSides[n]) {
      if (side.dir === 0) {
        padBefore[side.ax] = 1;
        valBefore[side.ax] = n;
      } else {
        padAfter[side.ax] = 1;
        valAfter[side.ax] = n;
      }
    }
  }

  const nx = dim + padBefore[0] + padAfter[0];
  const ny = dim + padBefore[1] + padAfter[1];
  const nz = dim + padBefore[2] + padAfter[2];
  const out = emptyMat3(nx, ny, nz, -1);

  for (let i = 0; i < dim; i++) {
    for (let j = 0; j < dim; j++) {
      for (let k = 0; k < dim; k++) {
        out[i + padBefore[0]][j + padBefore[1]][k + padBefore[2]] = mat[i][j][k];
      }
    }
  }

  if (padBefore[0]) for (let j = 0; j < ny; j++) for (let k = 0; k < nz; k++) out[0][j][k] = valBefore[0];
  if (padAfter[0]) for (let j = 0; j < ny; j++) for (let k = 0; k < nz; k++) out[nx - 1][j][k] = valAfter[0];
  if (padBefore[1]) for (let i = 0; i < nx; i++) for (let k = 0; k < nz; k++) out[i][0][k] = valBefore[1];
  if (padAfter[1]) for (let i = 0; i < nx; i++) for (let k = 0; k < nz; k++) out[i][ny - 1][k] = valAfter[1];
  if (padBefore[2]) for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) out[i][j][0] = valBefore[2];
  if (padAfter[2]) for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) out[i][j][nz - 1] = valAfter[2];

  for (const sidesA of fixedSides) {
    for (const sidesB of fixedSides) {
      for (const side of sidesA) {
        for (const side2 of sidesB) {
          if (side.ax === side2.ax) continue;
          for (let i = 0; i < dim + 2; i++) {
            const ind = [i, i, i];
            ind[side.ax] = side.dir * (sizeAlong(out, side.ax) - 1);
            ind[side2.ax] = side2.dir * (sizeAlong(out, side2.ax) - 1);
            if (
              ind[0] >= 0 &&
              ind[0] < nx &&
              ind[1] >= 0 &&
              ind[1] < ny &&
              ind[2] >= 0 &&
              ind[2] < nz
            ) {
              out[ind[0]][ind[1]][ind[2]] = -1;
            }
          }
        }
      }
    }
  }

  return out;
}

function sizeAlong(mat: Mat, ax: Axis): number {
  if (ax === 0) return mat.length;
  if (ax === 1) return mat[0]?.length ?? 0;
  return mat[0]?.[0]?.length ?? 0;
}

/** Evaluation.get_sliding_directions */
export function getSlidingDirections(
  mat: Mat,
  noc: number,
): { directions: Array<Array<[Axis, number]>>; counts: number[] } {
  const directions: Array<Array<[Axis, number]>> = [];
  const counts: number[] = [];
  for (let n = 0; n < noc; n++) {
    const matSliding: Array<[Axis, number]> = [];
    for (let ax = 0 as Axis; ax < 3; ax = (ax + 1) as Axis) {
      const oax = ([0, 1, 2] as Axis[]).filter((a) => a !== ax) as [Axis, Axis];
      for (let dir = 0; dir < 2; dir++) {
        let slides = true;
        const s0 = sizeAlong(mat, oax[0]);
        const s1 = sizeAlong(mat, oax[1]);
        const sAx = sizeAlong(mat, ax);
        outer: for (let i = 0; i < s0; i++) {
          for (let j = 0; j < s1; j++) {
            let firstSame = false;
            for (let t = 0; t < sAx; t++) {
              const k = dir === 0 ? sAx - t - 1 : t;
              const ind = insert(i, j, ax, k);
              const val = mat[ind[0]][ind[1]][ind[2]];
              if (val === n) {
                firstSame = true;
                continue;
              }
              if (firstSame && val !== -1) {
                slides = false;
                break outer;
              }
            }
          }
        }
        if (slides) matSliding.push([ax, dir]);
      }
    }
    directions.push(matSliding);
    counts.push(matSliding.length);
  }
  return { directions, counts };
}

function insert(i: number, j: number, ax: Axis, k: number): [number, number, number] {
  const ind = [i, j];
  ind.splice(ax, 0, k);
  return [ind[0], ind[1], ind[2]];
}

/** Evaluation.is_fab_direction_ok */
export function isFabDirectionOk(
  mat: Mat,
  ax: Axis,
  n: number,
): { ok: boolean; fabDir: number } {
  const dim = mat.length;
  let fabDir = 1;
  let isOk = false;
  for (let dir = 0; dir < 2; dir++) {
    isOk = true;
    outer: for (let i = 0; i < dim; i++) {
      for (let j = 0; j < dim; j++) {
        let foundFirstSame = false;
        for (let t = 0; t < dim; t++) {
          const k = dir === 0 ? dim - t - 1 : t;
          const ind = insert(i, j, ax, k);
          const val = mat[ind[0]][ind[1]][ind[2]];
          if (val === n) foundFirstSame = true;
          else if (foundFirstSame) {
            isOk = false;
            break outer;
          }
        }
      }
    }
    if (isOk) {
      fabDir = dir;
      break;
    }
  }
  return { ok: isOk, fabDir };
}

/** Evaluation.get_chessboard_vertics */
export function getChessboardVertices(
  mat: Mat,
  ax: Axis,
  n: number,
): { hit: boolean; verts: Array<[number, number, number]> } {
  const dim = mat.length;
  const verts: Array<[number, number, number]> = [];
  for (let i = 0; i < dim; i++) {
    for (let j = 0; j < dim; j++) {
      for (let k = 0; k < dim; k++) {
        const ind3d = [i, j, k];
        const ind2d = ind3d.filter((_, idx) => idx !== ax);
        if (ind2d[0] < 1 || ind2d[1] < 1) continue;
        const neighbors: number[][] = [];
        const flat: number[] = [];
        for (let x = -1; x < 1; x++) {
          const temp: number[] = [];
          for (let y = -1; y < 1; y++) {
            const nind2 = [ind2d[0] + x, ind2d[1] + y];
            const nind = [...nind2];
            nind.splice(ax, 0, ind3d[ax]);
            const val = mat[nind[0]][nind[1]][nind[2]];
            temp.push(val);
            flat.push(val);
          }
          neighbors.push(temp);
        }
        const cnt = flat.filter((v) => v === n).length;
        if (
          cnt === 2 &&
          neighbors[0][1] === neighbors[1][0] &&
          neighbors[0][0] === neighbors[1][1]
        ) {
          verts.push([i, j, k]);
        }
      }
    }
  }
  return { hit: verts.length > 0, verts };
}

function emptyMat(dim: number, fill: number): Mat {
  return Array.from({ length: dim }, () =>
    Array.from({ length: dim }, () => Array.from({ length: dim }, () => fill)),
  );
}

function emptyMat3(nx: number, ny: number, nz: number, fill: number): Mat {
  return Array.from({ length: nx }, () =>
    Array.from({ length: ny }, () => Array.from({ length: nz }, () => fill)),
  );
}
