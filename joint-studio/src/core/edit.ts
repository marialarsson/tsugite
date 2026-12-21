import type { JointParams } from "./types.js";

export type Cell = [number, number];

/** Flood same-height neighbors on a height field (Selection.get_same_height_neighbors). */
export function getSameHeightNeighbors(hfield: number[][], seed: Cell): Cell[] {
  const dim = hfield.length;
  const [sx, sy] = seed;
  const val = hfield[sx][sy];
  const key = (c: Cell) => `${c[0]},${c[1]}`;
  const seen = new Set<string>([key(seed)]);
  const out: Cell[] = [seed];
  const stack: Cell[] = [seed];
  while (stack.length) {
    const [x, y] = stack.pop()!;
    for (const [nx, ny] of [
      [x + 1, y],
      [x - 1, y],
      [x, y + 1],
      [x, y - 1],
    ] as Cell[]) {
      if (nx < 0 || ny < 0 || nx >= dim || ny >= dim) continue;
      const k = key([nx, ny]);
      if (seen.has(k)) continue;
      if (hfield[nx][ny] !== val) continue;
      seen.add(k);
      out.push([nx, ny]);
      stack.push([nx, ny]);
    }
  }
  return out;
}

/**
 * Edit height fields at faces to absolute height h.
 * `timberIndex` + `faceDir` (0=top interface of timber, 1=bottom) select which HF:
 * fieldIndex = timberIndex - faceDir (legacy Tsugite).
 */
export function editHeightFields(
  params: JointParams,
  faces: Cell[],
  height: number,
  timberIndex: number,
  faceDir: 0 | 1,
): JointParams {
  const hfs = cloneHfs(params.heightFields);
  const fieldIndex = timberIndex - faceDir;
  if (fieldIndex < 0 || fieldIndex >= hfs.length) {
    throw new Error(`Invalid height-field edit: timber=${timberIndex} dir=${faceDir}`);
  }
  const h = clamp(height, 0, params.resolution);
  for (const [i, j] of faces) {
    hfs[fieldIndex][i][j] = h;
    if (faceDir === 0) {
      for (let f = fieldIndex + 1; f < hfs.length; f++) {
        if (hfs[f][i][j] < h) hfs[f][i][j] = h;
      }
    } else {
      for (let f = 0; f < fieldIndex; f++) {
        if (hfs[f][i][j] > h) hfs[f][i][j] = h;
      }
    }
  }
  return { ...params, heightFields: hfs };
}

/** Randomize height fields (monotonic across fields). */
export function randomizeHeightFields(params: JointParams, rng = Math.random): JointParams {
  const dim = params.resolution;
  const noc = params.timberCount;
  const total = dim * dim * dim;
  // Ensure every timber owns a visible share of the joint (avoids "two floating voxels")
  const minPerTimber = Math.max(2, Math.floor(total / (noc * 3)));
  let best = onceRandomize(params, rng);
  for (let attempt = 0; attempt < 40; attempt++) {
    const candidate = onceRandomize(params, rng);
    if (minTimberVoxels(candidate) >= minPerTimber) return candidate;
    best = candidate;
  }
  return best;
}

function onceRandomize(params: JointParams, rng: () => number): JointParams {
  const dim = params.resolution;
  const hfs: number[][][] = [];
  let prev = Array.from({ length: dim }, () => Array.from({ length: dim }, () => 0));
  for (let n = 0; n < params.timberCount - 1; n++) {
    const hf = Array.from({ length: dim }, (_, i) =>
      Array.from({ length: dim }, (_, j) => {
        const lo = prev[i][j];
        return lo + Math.floor(rng() * (dim - lo + 1));
      }),
    );
    hfs.push(hf);
    prev = hf.map((row) => [...row]);
  }
  return { ...params, heightFields: hfs };
}

function minTimberVoxels(params: JointParams): number {
  // Local import avoided — count via height-field layer spans
  const dim = params.resolution;
  const hfs = params.heightFields;
  const counts = Array.from({ length: params.timberCount }, () => 0);
  for (let i = 0; i < dim; i++) {
    for (let j = 0; j < dim; j++) {
      for (let k = 0; k < dim; k++) {
        let owner = hfs.length;
        for (let n = 0; n < hfs.length; n++) {
          if (k < hfs[n][i][j]) {
            owner = n;
            break;
          }
          owner = n + 1;
        }
        counts[owner]++;
      }
    }
  }
  return Math.min(...counts);
}

export function clearHeightFields(params: JointParams): JointParams {
  const dim = params.resolution;
  const hfs = Array.from({ length: params.timberCount - 1 }, () =>
    Array.from({ length: dim }, () => Array.from({ length: dim }, () => 0)),
  );
  return { ...params, heightFields: hfs };
}

export function cloneHfs(hfs: number[][][]): number[][][] {
  return hfs.map((hf) => hf.map((row) => [...row]));
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, Math.round(v)));
}
