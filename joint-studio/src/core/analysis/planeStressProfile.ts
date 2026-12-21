/**
 * Plane-stress timing mesh for epic 85. Not a StructuralSolver plugin and not a stamp.
 * Constant-strain triangles, Jacobi conjugate gradient, on the CPU.
 */

export const INTERACTION_BUDGET_MS = 100;

/** Assumed only so the timing mesh has a Poisson effect. Not a graded timber property. */
export const PROFILE_POISSON = 0.3;

export interface PlaneStressSample {
  widthMm: number;
  heightMm: number;
  thicknessMm: number;
  /** Requested spacing. The mesh rounds to a whole cell count. */
  cellMm: number;
  actualCellWidthMm: number;
  actualCellHeightMm: number;
  nodeCount: number;
  /** Two degrees of freedom per node, including supports. */
  degreesOfFreedom: number;
  freeDegreesOfFreedom: number;
  elapsedMs: number;
  iterations: number;
  converged: boolean;
  missedInteractionBudget: boolean;
}

export interface UniaxialPatch {
  stressXMpa: number;
  stressYMpa: number;
  displacementXMm: number;
}

interface Csr {
  n: number;
  rowPtr: Int32Array;
  col: Int32Array;
  val: Float64Array;
  diag: Float64Array;
}

function triangleGeometry(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  x3: number,
  y3: number,
): { area: number; b: Float64Array } {
  const area2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1);
  const area = area2 / 2;
  if (!(area > 0)) throw new Error("negative-area");
  const inv = 1 / area2;
  const b1 = y2 - y3;
  const b2 = y3 - y1;
  const b3 = y1 - y2;
  const c1 = x3 - x2;
  const c2 = x1 - x3;
  const c3 = x2 - x1;
  const b = new Float64Array([
    b1 * inv, 0, b2 * inv, 0, b3 * inv, 0,
    0, c1 * inv, 0, c2 * inv, 0, c3 * inv,
    c1 * inv, b1 * inv, c2 * inv, b2 * inv, c3 * inv, b3 * inv,
  ]);
  return { area, b };
}

function planeStressD(elasticModulusMpa: number, poisson: number): Float64Array {
  const factor = elasticModulusMpa / (1 - poisson * poisson);
  return new Float64Array([
    factor, factor * poisson, 0,
    factor * poisson, factor, 0,
    0, 0, (factor * (1 - poisson)) / 2,
  ]);
}

function multiplyDB(d: Float64Array, b: Float64Array): Float64Array {
  const db = new Float64Array(18);
  for (let row = 0; row < 3; row++) {
    for (let col = 0; col < 6; col++) {
      let sum = 0;
      for (let k = 0; k < 3; k++) sum += (d[row * 3 + k] ?? 0) * (b[k * 6 + col] ?? 0);
      db[row * 6 + col] = sum;
    }
  }
  return db;
}

function triangleStiffness(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  x3: number,
  y3: number,
  elasticModulusMpa: number,
  poisson: number,
  thicknessMm: number,
): { ke: Float64Array; b: Float64Array } {
  const { area, b } = triangleGeometry(x1, y1, x2, y2, x3, y3);
  const db = multiplyDB(planeStressD(elasticModulusMpa, poisson), b);
  const ke = new Float64Array(36);
  const scale = thicknessMm * area;
  for (let row = 0; row < 6; row++) {
    for (let col = 0; col < 6; col++) {
      let sum = 0;
      for (let k = 0; k < 3; k++) sum += (b[k * 6 + row] ?? 0) * (db[k * 6 + col] ?? 0);
      ke[row * 6 + col] = scale * sum;
    }
  }
  return { ke, b };
}

function stressFromDisplacement(
  b: Float64Array,
  elasticModulusMpa: number,
  poisson: number,
  u: ArrayLike<number>,
): { sx: number; sy: number } {
  const d = planeStressD(elasticModulusMpa, poisson);
  const strain = [0, 0, 0];
  for (let row = 0; row < 3; row++) {
    let sum = 0;
    for (let col = 0; col < 6; col++) sum += (b[row * 6 + col] ?? 0) * (u[col] ?? 0);
    strain[row] = sum;
  }
  return {
    sx: (d[0] ?? 0) * strain[0]! + (d[1] ?? 0) * strain[1]! + (d[2] ?? 0) * strain[2]!,
    sy: (d[3] ?? 0) * strain[0]! + (d[4] ?? 0) * strain[1]! + (d[5] ?? 0) * strain[2]!,
  };
}

function compressTriplets(n: number, ii: Int32Array, jj: Int32Array, vv: Float64Array): Csr {
  const order = new Int32Array(ii.length);
  for (let i = 0; i < order.length; i++) order[i] = i;
  order.sort((a, b) => ii[a]! - ii[b]! || jj[a]! - jj[b]!);
  const rowCount = new Int32Array(n);
  let nnz = 0;
  let lastI = -1;
  let lastJ = -1;
  for (let k = 0; k < order.length; k++) {
    const index = order[k]!;
    const i = ii[index]!;
    const j = jj[index]!;
    if (i === lastI && j === lastJ) continue;
    rowCount[i] = (rowCount[i] ?? 0) + 1;
    nnz++;
    lastI = i;
    lastJ = j;
  }
  const rowPtr = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) rowPtr[i + 1] = (rowPtr[i] ?? 0) + (rowCount[i] ?? 0);
  const col = new Int32Array(nnz);
  const val = new Float64Array(nnz);
  const cursor = rowPtr.slice();
  lastI = -1;
  lastJ = -1;
  for (let k = 0; k < order.length; k++) {
    const index = order[k]!;
    const i = ii[index]!;
    const j = jj[index]!;
    if (i === lastI && j === lastJ) {
      val[(cursor[i] ?? 1) - 1] += vv[index]!;
      continue;
    }
    const dest = cursor[i] ?? 0;
    col[dest] = j;
    val[dest] = vv[index]!;
    cursor[i] = dest + 1;
    lastI = i;
    lastJ = j;
  }
  const diag = new Float64Array(n);
  for (let row = 0; row < n; row++) {
    for (let k = rowPtr[row]!; k < rowPtr[row + 1]!; k++) {
      if (col[k] === row) diag[row] = val[k]!;
    }
    if (diag[row] === 0) diag[row] = 1;
  }
  return { n, rowPtr, col, val, diag };
}

function matVec(csr: Csr, x: Float64Array, out: Float64Array): void {
  for (let row = 0; row < csr.n; row++) {
    let sum = 0;
    for (let k = csr.rowPtr[row]!; k < csr.rowPtr[row + 1]!; k++) {
      sum += csr.val[k]! * x[csr.col[k]!]!;
    }
    out[row] = sum;
  }
}

function dot(a: Float64Array, b: Float64Array): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i]! * b[i]!;
  return sum;
}

interface SolveStats {
  iterations: number;
  converged: boolean;
  elapsedMs: number;
  missed: boolean;
}

function conjugateGradient(csr: Csr, rhs: Float64Array, startedAt: number, budgetMs: number): {
  x: Float64Array;
  stats: SolveStats;
} {
  const n = csr.n;
  const x = new Float64Array(n);
  const r = rhs.slice();
  const z = new Float64Array(n);
  const p = new Float64Array(n);
  const ap = new Float64Array(n);
  const normB = Math.sqrt(dot(rhs, rhs));
  const tol = 1e-8 * (normB === 0 ? 1 : normB);
  for (let i = 0; i < n; i++) {
    z[i] = r[i]! / csr.diag[i]!;
    p[i] = z[i]!;
  }
  let rz = dot(r, z);
  let iterations = 0;
  let converged = normB === 0;
  const limit = Math.max(n, 1);
  while (iterations < limit && !converged) {
    if (performance.now() - startedAt > budgetMs) break;
    matVec(csr, p, ap);
    const pAp = dot(p, ap);
    if (!(pAp > 0)) break;
    const alpha = rz / pAp;
    for (let i = 0; i < n; i++) {
      x[i] += alpha * p[i]!;
      r[i] -= alpha * ap[i]!;
    }
    iterations++;
    if (Math.sqrt(dot(r, r)) <= tol) {
      converged = true;
      break;
    }
    for (let i = 0; i < n; i++) z[i] = r[i]! / csr.diag[i]!;
    const next = dot(r, z);
    const beta = next / rz;
    for (let i = 0; i < n; i++) p[i] = z[i]! + beta * p[i]!;
    rz = next;
  }
  const elapsedMs = performance.now() - startedAt;
  return {
    x,
    stats: {
      iterations,
      converged,
      elapsedMs,
      missed: elapsedMs > budgetMs,
    },
  };
}

function rectangularMesh(input: {
  widthMm: number;
  heightMm: number;
  thicknessMm: number;
  cellMm: number;
  elasticModulusMpa: number;
  poisson: number;
  /** Force in +y on each top-edge node. A negative value pushes down. */
  topLoadPerNodeN: number;
  /** When true, only the left edge is held in x and one corner in y (patch). */
  patch: boolean;
  budgetMs: number;
}): PlaneStressSample & { displacement: Float64Array; freeMap: Int32Array; nx: number; ny: number } {
  const { widthMm, heightMm, thicknessMm, cellMm, elasticModulusMpa, poisson, budgetMs } = input;
  if (!(widthMm > 0) || !(heightMm > 0) || !(thicknessMm > 0) || !(cellMm > 0)) {
    throw new Error("non-positive-mesh");
  }
  if (!(elasticModulusMpa > 0) || !(poisson > -1 && poisson < 0.5)) throw new Error("bad-material");
  const nx = Math.max(1, Math.round(widthMm / cellMm));
  const ny = Math.max(1, Math.round(heightMm / cellMm));
  const nodesX = nx + 1;
  const nodesY = ny + 1;
  const nodeCount = nodesX * nodesY;
  const startedAt = performance.now();
  const fixed = new Uint8Array(nodeCount * 2);
  const id = (ix: number, iy: number) => iy * nodesX + ix;
  if (input.patch) {
    for (let iy = 0; iy < nodesY; iy++) fixed[id(0, iy) * 2] = 1;
    fixed[id(0, 0) * 2 + 1] = 1;
  } else {
    for (let ix = 0; ix < nodesX; ix++) {
      fixed[id(ix, 0) * 2] = 1;
      fixed[id(ix, 0) * 2 + 1] = 1;
    }
  }
  const freeMap = new Int32Array(nodeCount * 2).fill(-1);
  let nFree = 0;
  for (let dof = 0; dof < freeMap.length; dof++) {
    if (!fixed[dof]) freeMap[dof] = nFree++;
  }
  const triangleCount = nx * ny * 2;
  const tripCount = triangleCount * 36;
  const ii = new Int32Array(tripCount);
  const jj = new Int32Array(tripCount);
  const vv = new Float64Array(tripCount);
  let cursor = 0;
  const pushKe = (ke: Float64Array, dofs: number[]) => {
    for (let row = 0; row < 6; row++) {
      const gi = freeMap[dofs[row]!] ?? -1;
      if (gi < 0) continue;
      for (let col = 0; col < 6; col++) {
        const gj = freeMap[dofs[col]!] ?? -1;
        if (gj < 0) continue;
        ii[cursor] = gi;
        jj[cursor] = gj;
        vv[cursor] = ke[row * 6 + col]!;
        cursor++;
      }
    }
  };
  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const x0 = (ix / nx) * widthMm;
      const x1 = ((ix + 1) / nx) * widthMm;
      const y0 = (iy / ny) * heightMm;
      const y1 = ((iy + 1) / ny) * heightMm;
      const n00 = id(ix, iy);
      const n10 = id(ix + 1, iy);
      const n11 = id(ix + 1, iy + 1);
      const n01 = id(ix, iy + 1);
      const lower = triangleStiffness(x0, y0, x1, y0, x1, y1, elasticModulusMpa, poisson, thicknessMm);
      const upper = triangleStiffness(x0, y0, x1, y1, x0, y1, elasticModulusMpa, poisson, thicknessMm);
      pushKe(lower.ke, [n00 * 2, n00 * 2 + 1, n10 * 2, n10 * 2 + 1, n11 * 2, n11 * 2 + 1]);
      pushKe(upper.ke, [n00 * 2, n00 * 2 + 1, n11 * 2, n11 * 2 + 1, n01 * 2, n01 * 2 + 1]);
    }
  }
  const csr = compressTriplets(nFree, ii.subarray(0, cursor), jj.subarray(0, cursor), vv.subarray(0, cursor));
  const rhs = new Float64Array(nFree);
  for (let ix = 0; ix < nodesX; ix++) {
    const dof = freeMap[id(ix, ny) * 2 + 1] ?? -1;
    if (dof >= 0) rhs[dof] = input.topLoadPerNodeN;
  }
  if (performance.now() - startedAt > budgetMs) {
    return {
      widthMm,
      heightMm,
      thicknessMm,
      cellMm,
      actualCellWidthMm: widthMm / nx,
      actualCellHeightMm: heightMm / ny,
      nodeCount,
      degreesOfFreedom: nodeCount * 2,
      freeDegreesOfFreedom: nFree,
      elapsedMs: performance.now() - startedAt,
      iterations: 0,
      converged: false,
      missedInteractionBudget: true,
      displacement: new Float64Array(nodeCount * 2),
      freeMap,
      nx,
      ny,
    };
  }
  const solved = conjugateGradient(csr, rhs, startedAt, budgetMs);
  const displacement = new Float64Array(nodeCount * 2);
  for (let dof = 0; dof < displacement.length; dof++) {
    const free = freeMap[dof] ?? -1;
    if (free >= 0) displacement[dof] = solved.x[free] ?? 0;
  }
  return {
    widthMm,
    heightMm,
    thicknessMm,
    cellMm,
    actualCellWidthMm: widthMm / nx,
    actualCellHeightMm: heightMm / ny,
    nodeCount,
    degreesOfFreedom: nodeCount * 2,
    freeDegreesOfFreedom: nFree,
    elapsedMs: solved.stats.elapsedMs,
    iterations: solved.stats.iterations,
    converged: solved.stats.converged,
    missedInteractionBudget: solved.stats.missed,
    displacement,
    freeMap,
    nx,
    ny,
  };
}

/**
 * One rectangle in uniform tension. Linear triangles reproduce a constant stress exactly.
 * σx = 2 N/mm² over 1000 × 200 × 100 mm, E = 11000 N/mm², ν = 0.3.
 */
export function uniaxialPatch(): UniaxialPatch {
  const thicknessMm = 100;
  const heightMm = 200;
  const stress = 2;
  const nodesX = 2;
  return patchWithRightEdgeLoad((stress * thicknessMm * heightMm) / nodesX);
}

function patchWithRightEdgeLoad(forcePerNodeN: number): UniaxialPatch {
  const widthMm = 1000;
  const heightMm = 200;
  const thicknessMm = 100;
  const elasticModulusMpa = 11000;
  const poisson = PROFILE_POISSON;
  const nx = 1;
  const ny = 1;
  const nodesX = 2;
  const id = (ix: number, iy: number) => iy * nodesX + ix;
  const fixed = new Uint8Array(8);
  fixed[id(0, 0) * 2] = 1;
  fixed[id(0, 1) * 2] = 1;
  fixed[id(0, 0) * 2 + 1] = 1;
  const freeMap = new Int32Array(8).fill(-1);
  let nFree = 0;
  for (let dof = 0; dof < 8; dof++) if (!fixed[dof]) freeMap[dof] = nFree++;
  const ii: number[] = [];
  const jj: number[] = [];
  const vv: number[] = [];
  const corners = [
    [0, 0, widthMm, 0, widthMm, heightMm, id(0, 0), id(1, 0), id(1, 1)],
    [0, 0, widthMm, heightMm, 0, heightMm, id(0, 0), id(1, 1), id(0, 1)],
  ];
  const beams: Float64Array[] = [];
  for (const corner of corners) {
    const [x1, y1, x2, y2, x3, y3, n1, n2, n3] = corner as number[];
    const tri = triangleStiffness(x1!, y1!, x2!, y2!, x3!, y3!, elasticModulusMpa, poisson, thicknessMm);
    beams.push(tri.b);
    const dofs = [n1! * 2, n1! * 2 + 1, n2! * 2, n2! * 2 + 1, n3! * 2, n3! * 2 + 1];
    for (let row = 0; row < 6; row++) {
      const gi = freeMap[dofs[row]!] ?? -1;
      if (gi < 0) continue;
      for (let col = 0; col < 6; col++) {
        const gj = freeMap[dofs[col]!] ?? -1;
        if (gj < 0) continue;
        ii.push(gi);
        jj.push(gj);
        vv.push(tri.ke[row * 6 + col]!);
      }
    }
  }
  const csr = compressTriplets(nFree, Int32Array.from(ii), Int32Array.from(jj), Float64Array.from(vv));
  const rhs = new Float64Array(nFree);
  for (const iy of [0, 1]) {
    const dof = freeMap[id(1, iy) * 2] ?? -1;
    if (dof >= 0) rhs[dof] = forcePerNodeN;
  }
  const solved = conjugateGradient(csr, rhs, performance.now(), 5_000);
  if (!solved.stats.converged) throw new Error("patch-did-not-converge");
  const u = new Float64Array(8);
  for (let dof = 0; dof < 8; dof++) {
    const free = freeMap[dof] ?? -1;
    if (free >= 0) u[dof] = solved.x[free] ?? 0;
  }
  const elementU = [
    [u[0]!, u[1]!, u[2]!, u[3]!, u[6]!, u[7]!],
    [u[0]!, u[1]!, u[6]!, u[7]!, u[4]!, u[5]!],
  ];
  let sx = 0;
  let sy = 0;
  elementU.forEach((disp, index) => {
    const stress = stressFromDisplacement(beams[index]!, elasticModulusMpa, poisson, disp);
    sx += stress.sx;
    sy += stress.sy;
  });
  return {
    stressXMpa: sx / 2,
    stressYMpa: sy / 2,
    displacementXMm: (u[id(1, 0) * 2]! + u[id(1, 1) * 2]!) / 2,
  };
}

/**
 * Time one wall mesh. The base is fixed. The top edge shares `topLoadN`.
 * Returns as soon as the clock passes the interaction budget.
 */
export function timePlaneStressWall(input: {
  widthMm: number;
  heightMm: number;
  thicknessMm: number;
  cellMm: number;
  elasticModulusMpa: number;
  poisson: number;
  topLoadN: number;
  budgetMs?: number;
}): PlaneStressSample {
  const nx = Math.max(1, Math.round(input.widthMm / input.cellMm));
  const nodesX = nx + 1;
  const { displacement: _displacement, freeMap: _freeMap, nx: _nx, ny: _ny, ...sample } = rectangularMesh({
    widthMm: input.widthMm,
    heightMm: input.heightMm,
    thicknessMm: input.thicknessMm,
    cellMm: input.cellMm,
    elasticModulusMpa: input.elasticModulusMpa,
    poisson: input.poisson,
    topLoadPerNodeN: input.topLoadN / nodesX,
    patch: false,
    budgetMs: input.budgetMs ?? INTERACTION_BUDGET_MS,
  });
  return sample;
}
