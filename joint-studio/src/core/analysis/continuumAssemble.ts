/**
 * Continuum stiffness assembly and post-process helpers.
 * Shared by the CPU oracle and the f32 GPU-algorithm path.
 */

import {
  CONTINUUM_CPU_NOT_A_STAMP,
  CONTINUUM_CPU_SOLVER_ID,
  CONTINUUM_GPU_SOLVER_ID,
  type ContinuumElementResult,
  type ContinuumModel,
  type ContinuumNodeDisplacement,
  type ContinuumReaction,
  type ContinuumResult,
} from "./continuumModel.js";

export interface ContinuumCsr {
  n: number;
  rowPtr: Int32Array;
  col: Int32Array;
  val: Float64Array;
  diag: Float64Array;
}

export interface ContinuumPreparedElement {
  elementId: string;
  b: Float64Array;
  dofs: number[];
  ke: Float64Array;
}

export interface ContinuumAssembled {
  model: ContinuumModel;
  nodeIndex: Map<string, number>;
  nDof: number;
  nFree: number;
  freeIndex: number[];
  fixed: boolean[];
  applied: number[];
  csr: ContinuumCsr;
  rhs: Float64Array;
  prepared: ContinuumPreparedElement[];
}

function requireFinite(value: number, code: string): void {
  if (!Number.isFinite(value)) throw new Error(code);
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
): { ke: Float64Array; b: Float64Array; area: number } {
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
  return { ke, b, area };
}

function stressFromDisplacement(
  b: Float64Array,
  elasticModulusMpa: number,
  poisson: number,
  u: ArrayLike<number>,
): { sx: number; sy: number; txy: number } {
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
    txy: (d[6] ?? 0) * strain[0]! + (d[7] ?? 0) * strain[1]! + (d[8] ?? 0) * strain[2]!,
  };
}

function vonMises(sx: number, sy: number, txy: number): number {
  return Math.sqrt(Math.max(0, sx * sx - sx * sy + sy * sy + 3 * txy * txy));
}

export function compressTriplets(n: number, ii: number[], jj: number[], vv: number[]): ContinuumCsr {
  const order = Array.from({ length: ii.length }, (_, i) => i);
  order.sort((a, b) => ii[a]! - ii[b]! || jj[a]! - jj[b]!);
  const rowCount = new Int32Array(n);
  let nnz = 0;
  let lastI = -1;
  let lastJ = -1;
  for (const index of order) {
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
  for (const index of order) {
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

export function csrMatVec(csr: ContinuumCsr, x: Float64Array, out: Float64Array): void {
  for (let row = 0; row < csr.n; row++) {
    let sum = 0;
    for (let k = csr.rowPtr[row]!; k < csr.rowPtr[row + 1]!; k++) {
      sum += csr.val[k]! * x[csr.col[k]!]!;
    }
    out[row] = sum;
  }
}

export function denseFromCsr(csr: ContinuumCsr): number[][] {
  const matrix = Array.from({ length: csr.n }, () => new Array<number>(csr.n).fill(0));
  for (let row = 0; row < csr.n; row++) {
    for (let k = csr.rowPtr[row]!; k < csr.rowPtr[row + 1]!; k++) {
      matrix[row]![csr.col[k]!] = csr.val[k]!;
    }
  }
  return matrix;
}

/** Validate the mesh and assemble the free-DOF CSR system on the CPU. */
export function assembleContinuumSystem(model: ContinuumModel): ContinuumAssembled {
  if (!model.nodes?.length || !model.elements?.length) throw new Error("continuum-model-required");
  const {
    thicknessMm,
    elasticModulusMpa,
    poisson,
    referenceStrengthMpa,
  } = model;
  requireFinite(thicknessMm, "non-positive-section");
  requireFinite(elasticModulusMpa, "bad-material");
  requireFinite(poisson, "bad-material");
  requireFinite(referenceStrengthMpa, "non-positive-section");
  if (!(thicknessMm > 0) || !(elasticModulusMpa > 0) || !(referenceStrengthMpa > 0)) {
    throw new Error("non-positive-section");
  }
  if (!(poisson > -1 && poisson < 0.5)) throw new Error("bad-material");

  const nodeIndex = new Map<string, number>();
  for (const node of model.nodes) {
    if (nodeIndex.has(node.id)) throw new Error("duplicate-node");
    requireFinite(node.xMm, "bad-coordinate");
    requireFinite(node.yMm, "bad-coordinate");
    nodeIndex.set(node.id, nodeIndex.size);
  }

  const nDof = model.nodes.length * 2;
  const fixed = new Array<boolean>(nDof).fill(false);
  const supported = new Set<string>();
  for (const support of model.supports) {
    const index = nodeIndex.get(support.nodeId);
    if (index === undefined) throw new Error("unknown-node");
    if (supported.has(support.nodeId)) throw new Error("duplicate-support");
    supported.add(support.nodeId);
    const base = index * 2;
    if (support.fixUx) fixed[base] = true;
    if (support.fixUy) fixed[base + 1] = true;
  }

  const applied = new Array<number>(nDof).fill(0);
  for (const load of model.loads) {
    const index = nodeIndex.get(load.nodeId);
    if (index === undefined) throw new Error("unknown-node");
    const base = index * 2;
    const fx = load.fxN ?? 0;
    const fy = load.fyN ?? 0;
    requireFinite(fx, "bad-load");
    requireFinite(fy, "bad-load");
    applied[base] = (applied[base] ?? 0) + fx;
    applied[base + 1] = (applied[base + 1] ?? 0) + fy;
  }

  const freeIndex = new Array<number>(nDof).fill(-1);
  let nFree = 0;
  for (let dof = 0; dof < nDof; dof++) {
    if (!fixed[dof]) freeIndex[dof] = nFree++;
  }
  if (nFree === 0) throw new Error("singular-continuum");

  const ii: number[] = [];
  const jj: number[] = [];
  const vv: number[] = [];
  const prepared: ContinuumPreparedElement[] = [];

  for (const element of model.elements) {
    if (!element.id) throw new Error("continuum-model-required");
    const idxs = element.nodeIds.map((id) => nodeIndex.get(id));
    if (idxs.some((index) => index === undefined)) throw new Error("unknown-node");
    const [i0, i1, i2] = idxs as [number, number, number];
    const n0 = model.nodes[i0]!;
    const n1 = model.nodes[i1]!;
    const n2 = model.nodes[i2]!;
    const tri = triangleStiffness(
      n0.xMm,
      n0.yMm,
      n1.xMm,
      n1.yMm,
      n2.xMm,
      n2.yMm,
      elasticModulusMpa,
      poisson,
      thicknessMm,
    );
    const dofs = [i0 * 2, i0 * 2 + 1, i1 * 2, i1 * 2 + 1, i2 * 2, i2 * 2 + 1];
    for (let row = 0; row < 6; row++) {
      const gi = freeIndex[dofs[row]!] ?? -1;
      if (gi < 0) continue;
      for (let col = 0; col < 6; col++) {
        const gj = freeIndex[dofs[col]!] ?? -1;
        if (gj < 0) continue;
        ii.push(gi);
        jj.push(gj);
        vv.push(tri.ke[row * 6 + col]!);
      }
    }
    prepared.push({ elementId: element.id, b: tri.b, dofs, ke: tri.ke });
  }

  const csr = compressTriplets(nFree, ii, jj, vv);
  const rhs = new Float64Array(nFree);
  for (let dof = 0; dof < nDof; dof++) {
    const free = freeIndex[dof] ?? -1;
    if (free >= 0) rhs[free] = applied[dof] ?? 0;
  }

  return {
    model,
    nodeIndex,
    nDof,
    nFree,
    freeIndex,
    fixed,
    applied,
    csr,
    rhs,
    prepared,
  };
}

/** f32 CSR + RHS packed for the GPU numeric path (and its Vitest twin). */
export interface ContinuumGpuBuffers {
  nFree: number;
  nnz: number;
  rowPtr: Uint32Array;
  col: Uint32Array;
  val: Float32Array;
  diag: Float32Array;
  rhs: Float32Array;
}

export function packContinuumGpuBuffers(assembled: ContinuumAssembled): ContinuumGpuBuffers {
  const { csr, rhs } = assembled;
  return {
    nFree: csr.n,
    nnz: csr.col.length,
    rowPtr: Uint32Array.from(csr.rowPtr),
    col: Uint32Array.from(csr.col),
    val: Float32Array.from(csr.val),
    diag: Float32Array.from(csr.diag),
    rhs: Float32Array.from(rhs),
  };
}

export function scatterFreeDisplacements(
  assembled: ContinuumAssembled,
  freeDisp: ArrayLike<number>,
): number[] {
  const displacement = new Array<number>(assembled.nDof).fill(0);
  for (let dof = 0; dof < assembled.nDof; dof++) {
    const free = assembled.freeIndex[dof] ?? -1;
    if (free >= 0) displacement[dof] = freeDisp[free] ?? 0;
  }
  return displacement;
}

export interface ContinuumResultMeta {
  backend: "cpu" | "gpu";
  solverId: typeof CONTINUUM_CPU_SOLVER_ID | typeof CONTINUUM_GPU_SOLVER_ID;
  message?: string;
}

/** Stress, utilization, and reactions from a full displacement vector (mm). */
export function postprocessContinuumDisplacements(
  assembled: ContinuumAssembled,
  displacement: ArrayLike<number>,
  meta: ContinuumResultMeta,
): ContinuumResult {
  const { model, prepared, applied, nodeIndex } = assembled;
  const { elasticModulusMpa, poisson, referenceStrengthMpa } = model;
  const internal = new Array<number>(assembled.nDof).fill(0);
  const elements: ContinuumElementResult[] = [];
  for (const item of prepared) {
    const uLocal = item.dofs.map((dof) => displacement[dof] ?? 0);
    for (let row = 0; row < 6; row++) {
      let force = 0;
      for (let col = 0; col < 6; col++) force += (item.ke[row * 6 + col] ?? 0) * (uLocal[col] ?? 0);
      const dof = item.dofs[row]!;
      internal[dof] = (internal[dof] ?? 0) + force;
    }
    const stress = stressFromDisplacement(item.b, elasticModulusMpa, poisson, uLocal);
    const vm = vonMises(stress.sx, stress.sy, stress.txy);
    elements.push({
      elementId: item.elementId,
      stressXMpa: stress.sx,
      stressYMpa: stress.sy,
      shearXyMpa: stress.txy,
      vonMisesMpa: vm,
      utilization: vm / referenceStrengthMpa,
    });
  }

  const reactions: ContinuumReaction[] = [];
  for (const support of model.supports) {
    const index = nodeIndex.get(support.nodeId)!;
    const base = index * 2;
    reactions.push({
      nodeId: support.nodeId,
      fxN: (internal[base] ?? 0) - (applied[base] ?? 0),
      fyN: (internal[base + 1] ?? 0) - (applied[base + 1] ?? 0),
    });
  }

  const nodes: ContinuumNodeDisplacement[] = model.nodes.map((node, index) => ({
    nodeId: node.id,
    uxMm: displacement[index * 2] ?? 0,
    uyMm: displacement[index * 2 + 1] ?? 0,
  }));
  const maxUtilization = elements.reduce((best, row) => Math.max(best, row.utilization), 0);
  return {
    ok: true,
    passed: maxUtilization <= 1,
    maxUtilization,
    notABuildingStamp: true,
    message: meta.message ?? CONTINUUM_CPU_NOT_A_STAMP,
    solverId: meta.solverId,
    backend: meta.backend,
    nodes,
    reactions,
    elements,
  };
}

/** Build a ContinuumResult from free-DOF displacements after an iterative solve. */
export function continuumResultFromFreeDisplacements(
  assembled: ContinuumAssembled,
  freeDisp: ArrayLike<number>,
  meta: ContinuumResultMeta,
): ContinuumResult {
  return postprocessContinuumDisplacements(
    assembled,
    scatterFreeDisplacements(assembled, freeDisp),
    meta,
  );
}
