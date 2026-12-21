/**
 * Port of Evaluation.get_breakable_voxels (+ outline helpers used for weak-grain lines).
 */
import type { Axis, FixedSide } from "./types.js";

type Mat = number[][][];
type Cell = [number, number];

interface RegionVertex {
  ind: Cell;
  neighbors: number[][];
  dia: boolean;
}

export function getBreakableVoxels(
  mat: Mat,
  fixedSides: FixedSide[],
  sax: Axis,
  n: number,
): {
  breakable: boolean;
  voxels: Array<[number, number, number]>;
  outlines: Array<[number, number, number]>;
} {
  const dim = mat.length;
  const outlineIndices: Array<[number, number, number]> = [];
  const voxelIndices: Array<[number, number, number]> = [];
  let breakable = false;

  if (!fixedSides[0]) {
    return { breakable: false, voxels: [], outlines: [] };
  }

  const gax = fixedSides[0].ax; // grain axis
  if (gax === sax) {
    return { breakable: false, voxels: [], outlines: [] };
  }

  const paxes = ([0, 1, 2] as Axis[]).filter((a) => a !== gax) as Axis[];

  for (const pax of paxes) {
    const potentiallyFragile: Cell[][][] = [];

    for (let layNum = 0; layNum < dim; layNum++) {
      const temp: Cell[][] = [];
      const layMat = layerMat(mat, pax, dim, layNum);

      for (let regNum = 0; regNum < dim * dim; regNum++) {
        void regNum;
        const seed = findFirst(layMat, n);
        if (!seed) break;
        const regInds = getSameNeighbors2d(layMat, [seed], n);
        const fixed = isConnectedToFixedSide2d(regInds, fixedSides, pax, dim);
        if (!fixed) temp.push(regInds);
        for (const [i, j] of regInds) layMat[i][j] = -1;
      }
      potentiallyFragile.push(temp);
    }

    for (let layNum = 0; layNum < dim; layNum++) {
      const layMat = layerMat(mat, pax, dim, layNum);

      for (const regInds of potentiallyFragile[layNum]) {
        const fixedNeighbors = [false, false];

        for (const regInd of regInds) {
          const ind3d = insert(regInd[0], regInd[1], pax, layNum);
          for (const dir of [-1, 1] as const) {
            const ind3dDir: [number, number, number] = [...ind3d];
            ind3dDir[pax] += dir;
            if (ind3dDir[pax] < 0 || ind3dDir[pax] >= dim) continue;
            const val = mat[ind3dDir[0]][ind3dDir[1]][ind3dDir[2]];
            if (val !== n) continue;

            let attachedToFragile = false;
            const ind2dDir = [ind3dDir[0], ind3dDir[1], ind3dDir[2]].filter(
              (_, idx) => idx !== pax,
            ) as Cell;
            const neighborLay = layNum + dir;
            if (neighborLay >= 0 && neighborLay < dim) {
              for (const dirRegInds of potentiallyFragile[neighborLay]) {
                for (const dirInd of dirRegInds) {
                  if (dirInd[0] === ind2dDir[0] && dirInd[1] === ind2dDir[1]) {
                    attachedToFragile = true;
                    break;
                  }
                }
                if (attachedToFragile) break;
              }
            }
            if (!attachedToFragile) {
              fixedNeighbors[dir === -1 ? 0 : 1] = true;
            }
          }
        }

        if (!fixedNeighbors[0] || !fixedNeighbors[1]) {
          breakable = true;
          for (const ind of regInds) {
            voxelIndices.push(insert(ind[0], ind[1], pax, layNum));
          }

          let outline = getRegionOutline(regInds, layMat, n);
          outline = getOrderedOutline(outline);
          if (outline.length > 0) {
            outline = [...outline, outline[0]];
            for (let dir = 0; dir < 2; dir++) {
              for (let i = 0; i < outline.length - 1; i++) {
                for (let j = 0; j < 2; j++) {
                  const oind = [...outline[i + j].ind] as number[];
                  oind.splice(pax, 0, layNum);
                  oind[pax] += dir;
                  outlineIndices.push([oind[0], oind[1], oind[2]]);
                }
              }
            }
          }
        }
      }
    }
  }

  return { breakable, voxels: voxelIndices, outlines: outlineIndices };
}

function layerMat(mat: Mat, ax: Axis, dim: number, layNum: number): number[][] {
  const out = Array.from({ length: dim }, () => Array.from({ length: dim }, () => 0));
  for (let i = 0; i < dim; i++) {
    for (let j = 0; j < dim; j++) {
      const ind = insert(i, j, ax, layNum);
      out[i][j] = mat[ind[0]][ind[1]][ind[2]];
    }
  }
  return out;
}

function insert(i: number, j: number, ax: Axis, k: number): [number, number, number] {
  const ind = [i, j];
  ind.splice(ax, 0, k);
  return [ind[0], ind[1], ind[2]];
}

function findFirst(mat: number[][], n: number): Cell | null {
  for (let i = 0; i < mat.length; i++) {
    for (let j = 0; j < mat[i].length; j++) {
      if (mat[i][j] === n) return [i, j];
    }
  }
  return null;
}

/** Evaluation.get_same_neighbors_2d */
function getSameNeighbors2d(mat2: number[][], inds: Cell[], val: number): Cell[] {
  const newInds = inds.map((c) => [...c] as Cell);
  let changed = true;
  while (changed) {
    changed = false;
    const snapshot = [...newInds];
    for (const ind of snapshot) {
      for (let ax = 0; ax < 2; ax++) {
        for (const dir of [-1, 1]) {
          const ind2: Cell = [ind[0], ind[1]];
          ind2[ax] += dir;
          if (ind2[ax] < 0 || ind2[ax] >= mat2.length) continue;
          if (mat2[ind2[0]][ind2[1]] !== val) continue;
          if (!newInds.some((c) => c[0] === ind2[0] && c[1] === ind2[1])) {
            newInds.push(ind2);
            changed = true;
          }
        }
      }
    }
  }
  return newInds;
}

function isConnectedToFixedSide2d(
  inds: Cell[],
  fixedSides: FixedSide[],
  ax: Axis,
  dim: number,
): boolean {
  for (const side of fixedSides) {
    const fax2dFlags = [0, 0, 0];
    fax2dFlags[side.ax] = 1;
    fax2dFlags.splice(ax, 1);
    const fax2d = fax2dFlags.indexOf(1);
    if (fax2d < 0) continue;
    for (const ind of inds) {
      if (ind[fax2d] === side.dir * (dim - 1)) return true;
    }
  }
  return false;
}

/** Evaluation.get_neighbors_2d + get_region_outline (simplified RegionVertex) */
function getRegionOutline(regInds: Cell[], layMat: number[][], n: number): RegionVertex[] {
  void n;
  const regVerts: RegionVertex[] = [];
  for (let i = 0; i < layMat.length + 1; i++) {
    for (let j = 0; j < layMat.length + 1; j++) {
      const ind: Cell = [i, j];
      const { inOut, values } = getNeighbors2d(ind, regInds, layMat);
      const flat = inOut.flat();
      if (flat.some((t) => t === 0) && !flat.every((t) => t === 0)) {
        const dia1 = inOut[0][1] === inOut[1][0];
        const dia2 = inOut[0][0] === inOut[1][1];
        const sum0 = flat.filter((t) => t === 0).length;
        const sum1 = flat.filter((t) => t === 1).length;
        if (sum0 === 2 && sum1 === 2 && dia1 && dia2) {
          for (const oind of [
            [0, 1],
            [1, 0],
          ] as Cell[]) {
            if (inOut[oind[0]][oind[1]] !== 0) continue;
            const oneigbors = inOut.map((row) => [...row]);
            oneigbors[oind[0]][oind[1]] = 1;
            regVerts.push({ ind: [...ind], neighbors: oneigbors, dia: true });
          }
        } else {
          regVerts.push({ ind: [...ind], neighbors: inOut, dia: false });
        }
      }
      void values;
    }
  }
  return regVerts;
}

function getNeighbors2d(
  ind: Cell,
  regInds: Cell[],
  layMat: number[][],
): { inOut: number[][]; values: (number | null)[][] } {
  const inOut: number[][] = [];
  const values: (number | null)[][] = [];
  for (let add0 = -1; add0 < 1; add0++) {
    const temp: number[] = [];
    const temp2: (number | null)[] = [];
    for (let add1 = -1; add1 < 1; add1++) {
      const nind: Cell = [ind[0] + add0, ind[1] + add1];
      let type = -1;
      let val: number | null = null;
      for (const rind of regInds) {
        if (rind[0] === nind[0] && rind[1] === nind[1]) {
          type = 0;
          break;
        }
      }
      if (type !== 0) {
        if (
          nind[0] < 0 ||
          nind[1] < 0 ||
          nind[0] >= layMat.length ||
          nind[1] >= layMat.length
        ) {
          type = 1;
          val = -1;
        } else if (layMat[nind[0]][nind[1]] < 0) {
          type = 1;
        } else {
          type = 1;
        }
      }
      if (val === null) {
        if (
          nind[0] >= 0 &&
          nind[1] >= 0 &&
          nind[0] < layMat.length &&
          nind[1] < layMat.length
        ) {
          val = layMat[nind[0]][nind[1]];
        } else {
          val = -1;
        }
      }
      temp.push(type);
      temp2.push(val);
    }
    inOut.push(temp);
    values.push(temp2);
  }
  return { inOut, values };
}

/** Evaluation.get_ordered_outline */
function getOrderedOutline(verts: RegionVertex[]): RegionVertex[] {
  if (verts.length === 0) return [];
  const pool = [...verts];
  const ord: RegionVertex[] = [pool[0]];
  pool.splice(0, 1);
  const browseNum = pool.length;
  for (let i = 0; i < browseNum; i++) {
    let foundNext = false;
    for (let vax = 0; vax < 2; vax++) {
      for (const vdir of [-1, 1]) {
        const nextInd: Cell = [...ord[ord.length - 1].ind];
        nextInd[vax] += vdir;
        for (let vi = 0; vi < pool.length; vi++) {
          const rv = pool[vi];
          if (rv.ind[0] !== nextInd[0] || rv.ind[1] !== nextInd[1]) continue;
          if (
            ord.length > 1 &&
            rv.ind[0] === ord[ord.length - 2].ind[0] &&
            rv.ind[1] === ord[ord.length - 2].ind[1]
          ) {
            break;
          }
          const pNeig = ord[ord.length - 1].neighbors;
          const vaxval = ((vdir + 1) / 2) | 0;
          const nind0 = [0, 0];
          nind0[vax] = vaxval;
          const nind1 = [1, 1];
          nind1[vax] = vaxval;
          const ne0 = pNeig[nind0[0]][nind0[1]];
          const ne1 = pNeig[nind1[0]][nind1[1]];
          if (ne0 !== 1 && ne1 !== 1) continue;
          if ((((ne0 + 1) / 2) | 0) === (((ne1 + 1) / 2) | 0)) continue;

          const nind0b = [0, 0];
          nind0b[vax] = 1 - vaxval;
          const nind1b = [1, 1];
          nind1b[vax] = 1 - vaxval;
          const rne0 = rv.neighbors[nind0b[0]][nind0b[1]];
          const rne1 = rv.neighbors[nind1b[0]][nind1b[1]];
          if (rne0 !== 1 && rne1 !== 1) continue;
          if ((((rne0 + 1) / 2) | 0) === (((rne1 + 1) / 2) | 0)) continue;

          foundNext = true;
          ord.push(rv);
          pool.splice(vi, 1);
          break;
        }
        if (foundNext) break;
      }
      if (foundNext) break;
    }
    if (!foundNext) break;
  }
  return ord;
}
